use crate::reply::reply_into_response;
use kapsl_retrieval::rag::{RagAugmentError, RagQuery, RagService};
use serde::{Deserialize, Serialize};
use serde_json::json;
use warp::Filter;

#[derive(Debug, Deserialize)]
struct RagQueryRequest {
    workspace_id: String,
    query: String,
    source_id: Option<String>,
    source_ids: Option<Vec<String>>,
    top_k: Option<usize>,
    min_score: Option<f32>,
    tenant_id: Option<String>,
    #[serde(default)]
    allowed_users: Vec<String>,
    #[serde(default)]
    allowed_groups: Vec<String>,
}

impl From<RagQueryRequest> for RagQuery {
    fn from(request: RagQueryRequest) -> Self {
        Self {
            workspace_id: request.workspace_id.trim().to_string(),
            tenant_id: request.tenant_id,
            text: request.query,
            source_id: request.source_id,
            source_ids: request.source_ids,
            top_k: request.top_k,
            min_score: request.min_score,
            allowed_users: request.allowed_users,
            allowed_groups: request.allowed_groups,
        }
    }
}

pub(crate) fn build_rag_routes(
    rag: RagService,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let query_rag = warp::path!("api" / "rag" / "query")
        .and(warp::post())
        .and(warp::body::json())
        .and_then(move |req: RagQueryRequest| {
            let rag = rag.clone();
            async move {
                use warp::http::StatusCode;

                #[derive(Serialize)]
                struct ErrorResponse {
                    error: String,
                }

                let query = RagQuery::from(req);
                let workspace_id = query.workspace_id.clone();
                match rag.query_chunks(query).await {
                    Ok(matches) => {
                        let count = matches.len();
                        Ok::<_, warp::Rejection>(warp::reply::with_status(
                            warp::reply::json(&json!({
                                "status": "ok",
                                "workspace_id": workspace_id,
                                "matches": matches,
                                "count": count
                            })),
                            StatusCode::OK,
                        ))
                    }
                    Err(RagAugmentError::BadRequest(error)) => Ok(warp::reply::with_status(
                        warp::reply::json(&ErrorResponse { error }),
                        StatusCode::BAD_REQUEST,
                    )),
                    Err(RagAugmentError::Internal(error)) => Ok(warp::reply::with_status(
                        warp::reply::json(&ErrorResponse { error }),
                        StatusCode::INTERNAL_SERVER_ERROR,
                    )),
                }
            }
        });

    query_rag.map(reply_into_response).boxed()
}
