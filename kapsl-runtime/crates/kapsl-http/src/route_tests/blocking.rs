//! Routes whose work blocks a thread - building, pushing and pulling
//! packages, the extension marketplace - run it off the async workers, so
//! the engine keeps answering its other requests meanwhile.
//!
//! These tests run on one worker, which stands in for every worker being
//! taken by such a request.

use crate::engine::{build_engine_routes, PackageOperations};
use crate::route_tests::extensions::{extension_routes, Stores};
use crate::route_tests::local_request;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use warp::http::StatusCode;
use warp::Filter;

/// Holds blocking work until the test has seen another request answered.
/// Work that waits too long gives up, so that a test whose worker it blocks
/// fails instead of hanging.
pub(super) struct Gate {
    arrived: tokio::sync::Semaphore,
    open: Mutex<bool>,
    opened: Condvar,
}

impl Gate {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            arrived: tokio::sync::Semaphore::new(0),
            open: Mutex::new(false),
            opened: Condvar::new(),
        })
    }

    /// Block this thread until the gate opens. Whether it did in time.
    pub(super) fn pass(&self) -> bool {
        self.arrived.add_permits(1);
        let open = self.open.lock().unwrap();
        *self
            .opened
            .wait_timeout_while(open, Duration::from_secs(3), |open| !*open)
            .unwrap()
            .0
    }

    async fn arrival(&self) {
        self.arrived.acquire().await.unwrap().forget();
    }

    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.opened.notify_all();
    }
}

type Routes = warp::filters::BoxedFilter<(warp::reply::Response,)>;

/// The reply to `slow`, whose work waits at `gate` until the runtime has
/// answered another request.
async fn reply_while_others_are_answered(
    slow: warp::test::RequestBuilder,
    routes: Routes,
    gate: &Gate,
) -> (StatusCode, serde_json::Value) {
    let slow = tokio::spawn(async move { slow.reply(&routes).await });
    gate.arrival().await;

    // Spawned, so that a worker has to serve it, as in the engine.
    let other = tokio::spawn(async {
        let health = warp::path!("api" / "health").map(|| "ok");
        local_request().path("/api/health").reply(&health).await
    });
    assert_eq!(other.await.unwrap().status(), StatusCode::OK);
    gate.open();

    let reply = slow.await.expect("slow request");
    let body = serde_json::from_slice(reply.body()).expect("JSON reply");
    (reply.status(), body)
}

/// Packaging that waits at a gate, and panics when it has none.
struct SlowPackaging(Option<Arc<Gate>>);

impl SlowPackaging {
    fn work(&self) -> Result<serde_json::Value, String> {
        let gate = self.0.as_ref().expect("packaging broke");
        if gate.pass() {
            Ok(serde_json::json!({"done": true}))
        } else {
            Err("no other request was answered meanwhile".to_string())
        }
    }
}

impl PackageOperations for SlowPackaging {
    type PackageRequest = serde_json::Value;
    type PackageResponse = serde_json::Value;
    type PushRequest = serde_json::Value;
    type PushResponse = serde_json::Value;
    type PullRequest = serde_json::Value;
    type PullResponse = serde_json::Value;
    type RemoteArtifacts = serde_json::Value;

    fn default_remote_url(&self) -> &str {
        "http://127.0.0.1:9"
    }

    fn package(&self, _request: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.work()
    }

    fn push(&self, _request: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.work()
    }

    fn pull(&self, _request: &serde_json::Value) -> Result<serde_json::Value, String> {
        self.work()
    }

    fn remote_artifacts(&self, _remote_url: Option<&str>) -> Result<serde_json::Value, String> {
        self.work()
    }
}

/// A request for each packaging route.
fn packaging_requests() -> [(&'static str, warp::test::RequestBuilder); 4] {
    let post = |path| local_request().method("POST").path(path).body("{}");
    [
        ("package", post("/api/engine/package")),
        ("push", post("/api/engine/push")),
        ("pull", post("/api/engine/pull")),
        (
            "remote-artifacts",
            local_request().path("/api/engine/remote-artifacts"),
        ),
    ]
}

fn packaging_routes(gate: Option<Arc<Gate>>) -> Routes {
    let routes = build_engine_routes(Arc::new(SlowPackaging(gate)));
    routes.reader.or(routes.admin).unify().boxed()
}

async fn packaging_leaves_the_workers_free(route: &str) {
    for (name, request) in packaging_requests() {
        if name != route {
            continue;
        }
        let gate = Gate::new();
        let routes = packaging_routes(Some(gate.clone()));
        let (status, body) = reply_while_others_are_answered(request, routes, &gate).await;
        assert_eq!(body, serde_json::json!({"done": true}));
        assert_eq!(status, StatusCode::OK);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_package_build_leaves_the_workers_free() {
    packaging_leaves_the_workers_free("package").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_push_leaves_the_workers_free() {
    packaging_leaves_the_workers_free("push").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_pull_leaves_the_workers_free() {
    packaging_leaves_the_workers_free("pull").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn listing_remote_artifacts_leaves_the_workers_free() {
    packaging_leaves_the_workers_free("remote-artifacts").await;
}

/// Work that panics is answered like any other server error.
#[tokio::test]
async fn work_that_panics_is_answered_with_an_error() {
    let routes = packaging_routes(None);
    for (name, request) in packaging_requests() {
        let reply = request.reply(&routes).await;
        assert_eq!(reply.status(), StatusCode::INTERNAL_SERVER_ERROR, "{name}");
        let body: serde_json::Value = serde_json::from_slice(reply.body()).expect("JSON reply");
        assert!(body["error"].is_string(), "{name}: {body}");
    }
}

/// The URL of a marketplace that answers each request with an empty catalog
/// once `gate` opens, and with an error if it does not open in time.
fn slow_marketplace(gate: Arc<Gate>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/extensions", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut request = BufReader::new(stream.try_clone().unwrap()).lines();
        while request.next().is_some_and(|line| !line.unwrap().is_empty()) {}
        let status = if gate.pass() { "200 OK" } else { "504 Late" };
        let _ = write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n[]"
        );
    });
    url
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn listing_the_marketplace_leaves_the_workers_free() {
    let gate = Gate::new();
    let url = slow_marketplace(gate.clone());
    let stores = Stores::new();
    let request = local_request().path(&format!(
        "/api/extensions/marketplace?marketplace_url={url}"
    ));

    let (status, body) =
        reply_while_others_are_answered(request, extension_routes(&stores), &gate).await;

    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, serde_json::json!([]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn installing_from_the_marketplace_leaves_the_workers_free() {
    let gate = Gate::new();
    let url = slow_marketplace(gate.clone());
    let stores = Stores::new();
    let request = local_request()
        .method("POST")
        .path("/api/extensions/install")
        .json(&serde_json::json!({
            "extension_id": "connector.demo",
            "marketplace_url": url,
        }));

    let (status, body) =
        reply_while_others_are_answered(request, extension_routes(&stores), &gate).await;

    // The catalog was read, and does not list the extension.
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let error = body["error"].as_str().expect("an error");
    assert!(
        error.contains("was not found in the marketplace catalog"),
        "{error}"
    );
}
