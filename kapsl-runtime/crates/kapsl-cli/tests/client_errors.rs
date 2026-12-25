//! The runtime client commands as a person sees them when a call fails: one
//! `error: <message>` line on standard error and exit code 1, with the
//! runtime's own message when it sent one. Every run keeps standard input
//! open and silent, as a CI runner or a parent process leaves it, so a
//! command that waits on it fails here instead of hanging.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// Generous: on Windows a refused loopback connection takes about 2 s.
const DEADLINE: Duration = Duration::from_secs(60);

/// A loopback port nothing listens on.
fn closed_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind a free port");
    listener.local_addr().expect("local address").port()
}

/// A stand-in runtime that answers every request with `status` and the JSON
/// `body`, the way the runtime refuses requests.
fn refusing_runtime(status: &'static str, body: &'static str) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind the stand-in runtime");
    let port = listener.local_addr().expect("local address").port();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let _ = answer(stream, status, body);
        }
    });
    port
}

/// Reads one request, its body included, and sends the response.
fn answer(mut stream: TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut content_length = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut request_body = vec![0; content_length];
    reader.read_exact(&mut request_body)?;
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    )?;
    stream.flush()
}

/// Runs `kapsl` with `args` against loopback, without tokens or proxies from
/// the environment, standard input open and never written.
fn run_kapsl(args: &[String]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kapsl"));
    command
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost");
    for variable in [
        "KAPSL_API_TOKEN_READER",
        "KAPSL_API_TOKEN_WRITER",
        "KAPSL_API_TOKEN_ADMIN",
        "KAPSL_LOG_FORMAT",
        "RUST_LOG",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ] {
        command.env_remove(variable);
    }
    let mut child = command.spawn().expect("start kapsl");
    let open_stdin = child.stdin.take();
    let deadline = Instant::now() + DEADLINE;
    while child.try_wait().expect("poll kapsl").is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            panic!(
                "`kapsl {}` did not finish within {DEADLINE:?}",
                args.join(" ")
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    drop(open_stdin);
    child.wait_with_output().expect("read kapsl's output")
}

/// The error line of a failed run, after checking it failed with code 1 and
/// printed the error as a message, not in Rust's debug form.
fn error_line(args: &[&str], port: u16) -> String {
    let mut args: Vec<String> = args.iter().map(|arg| arg.to_string()).collect();
    args.extend(["--http-port".to_string(), port.to_string()]);
    let output = run_kapsl(&args);
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(
        output.status.code(),
        Some(1),
        "`kapsl {}` exit status; stderr: {stderr}",
        args.join(" ")
    );
    assert!(
        !stderr.contains("Custom {") && !stderr.contains("Error: "),
        "debug-form error: {stderr}"
    );
    stderr
        .lines()
        .last()
        .unwrap_or_default()
        .trim_end()
        .to_string()
}

#[test]
fn an_unreachable_runtime_is_one_readable_error() {
    let port = closed_port();
    let unreachable = format!("cannot reach a Kapsl runtime at http://127.0.0.1:{port} (");
    for (args, prefix) in [
        (&["list"][..], ""),
        (&["show", "qwen"][..], ""),
        (&["try", "bge", "a cat"][..], ""),
        (&["remove-model", "2"][..], "Failed to remove model 2: "),
        (
            &["extension", "install", "connector.s3"][..],
            "Failed to install extension `connector.s3`: ",
        ),
    ] {
        let line = error_line(args, port);
        let expected = format!("error: {prefix}{unreachable}");
        assert!(
            line.starts_with(&expected),
            "expected `{expected}...`, got `{line}`"
        );
    }
}

#[test]
fn a_missing_token_names_the_token_each_command_needs() {
    let port = refusing_runtime("401 Unauthorized", r#"{"error":"Unauthorized"}"#);
    let hint = |role: &str, variable: &str| {
        format!(
            "the runtime requires an API token: pass {role} token with --auth-token or set \
             {variable}."
        )
    };
    let reader = hint("a reader", "KAPSL_API_TOKEN_READER");
    assert_eq!(error_line(&["list"], port), format!("error: {reader}"));
    assert_eq!(
        error_line(&["show", "qwen"], port),
        format!("error: {reader}")
    );
    assert_eq!(
        error_line(&["try", "bge", "a cat"], port),
        format!("error: {reader}")
    );
    assert_eq!(
        error_line(&["remove-model", "2"], port),
        format!(
            "error: Failed to remove model 2: {}",
            hint("an admin", "KAPSL_API_TOKEN_ADMIN")
        )
    );
    assert_eq!(
        error_line(&["extension", "install", "connector.s3"], port),
        format!(
            "error: Failed to install extension `connector.s3`: {}",
            hint("a writer", "KAPSL_API_TOKEN_WRITER")
        )
    );
}

#[test]
fn the_runtime_s_own_message_reaches_the_person() {
    let missing = refusing_runtime("404 Not Found", r#"{"error":"Model ID 2 not found"}"#);
    assert_eq!(
        error_line(&["remove-model", "2"], missing),
        "error: Failed to remove model 2: Model ID 2 not found"
    );
    let refused = refusing_runtime(
        "400 Bad Request",
        r#"{"error":"Extension connector.s3 is not in the marketplace"}"#,
    );
    assert_eq!(
        error_line(&["extension", "install", "connector.s3"], refused),
        "error: Failed to install extension `connector.s3`: \
         Extension connector.s3 is not in the marketplace"
    );
    let busy = refusing_runtime(
        "503 Service Unavailable",
        r#"{"error":{"message":"The runtime is starting."}}"#,
    );
    assert_eq!(
        error_line(&["list"], busy),
        "error: The runtime is starting."
    );
}
