use slither_server::{build_router, spawn_game_loop, AppState, ServerConfig};
use tokio::net::TcpListener;
use tracing::info;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "slither_server=info".into()),
        )
        .init();

    let cfg = ServerConfig::from_env();
    let bind_addr = cfg.bind_addr.clone();
    let state = AppState::new(cfg);

    let _loop_handle = spawn_game_loop(state.clone());
    let app = build_router(state);

    let listener = TcpListener::bind(&bind_addr)
        .await
        .expect("failed to bind TCP listener");
    info!("slither-server listening on http://{bind_addr}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("axum server error");
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("Shutdown signal received");
}
