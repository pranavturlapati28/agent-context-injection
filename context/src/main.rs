
use context::{AppState, app, Config};


#[tokio::main]
async fn main() {
    let config = Config::from_env();
    let state = AppState {};

    let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{}", config.port))
        .await
        .unwrap();


    axum::serve(listener, app(state)).await.unwrap();
}