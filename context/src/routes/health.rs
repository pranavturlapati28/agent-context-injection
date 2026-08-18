use axum::{
    extract::Json,
    routing::{get},
    Router,
};
use crate::{AppState};
use serde::Serialize;


#[derive(Serialize)]
pub struct HealthResponse {
    pub api_status: String,
}


pub fn health_router() -> Router<AppState> {
    Router::new()
        .route("/health", get(health))
}


async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        api_status: String::from("ok"),
    })
}
