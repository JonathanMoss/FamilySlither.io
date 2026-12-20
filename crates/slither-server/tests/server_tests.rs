use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use slither_server::agent::{AgentActionResponse, AgentJoinResponse, AgentStateSummary};
use slither_server::mcp::JsonRpcResponse;
use slither_server::protocol::{
    encode_input, encode_join, encode_ping, S2C_PONG, S2C_SNAPSHOT, S2C_WELCOME,
};
use slither_server::{build_router, spawn_game_loop, AppState, ServerConfig};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;

async fn spawn_test_server() -> (SocketAddr, tokio::task::JoinHandle<()>, tokio::task::JoinHandle<()>) {
    let mut cfg = ServerConfig::default();
    cfg.arena.arena_radius = 1200.0;
    cfg.arena.min_bots = 3;
    cfg.arena.target_ambient_pellets = 120;
    cfg.tick_rate_hz = 60;
    cfg.arena.tick_dt = 1.0 / 60.0;

    let state = AppState::new(cfg);
    let loop_handle = spawn_game_loop(state.clone());
    let app = build_router(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    (addr, server_handle, loop_handle)
}

#[tokio::test]
async fn healthz_and_prometheus_metrics_work() {
    let (addr, server_h, loop_h) = spawn_test_server().await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // Let a few ticks run.
    tokio::time::sleep(Duration::from_millis(80)).await;

    let health: Value = client
        .get(format!("http://{addr}/healthz"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");
    assert!(health["tick"].as_u64().unwrap() >= 1);
    assert!(health["snakes"].as_u64().unwrap() >= 3);

    let metrics_text = client
        .get(format!("http://{addr}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_text.contains("slither_ticks_total "));
    assert!(metrics_text.contains("slither_snakes_alive "));
    assert!(metrics_text.contains("slither_pellets_count "));

    server_h.abort();
    loop_h.abort();
}

#[tokio::test]
async fn websocket_multiplayer_binary_sync_and_ping_pong() {
    let (addr, server_h, loop_h) = spawn_test_server().await;
    let ws_url = format!("ws://{addr}/ws");

    let (mut ws1, _) = tokio_tungstenite::connect_async(&ws_url).await.unwrap();
    let (mut ws2, _) = tokio_tungstenite::connect_async(&ws_url).await.unwrap();

    // Both clients join (ws1 requests debug raycasts).
    ws1.send(Message::Binary(encode_join("Alice", 1, true).into()))
        .await
        .unwrap();
    ws2.send(Message::Binary(encode_join("Bob", 2, false).into()))
        .await
        .unwrap();

    // Read S2C_WELCOME for both clients.
    let id1 = read_welcome(&mut ws1).await;
    let id2 = read_welcome(&mut ws2).await;
    assert_ne!(id1, id2);

    // Send Ping + Input from Alice.
    let ping_ts = 123_456_789u64;
    ws1.send(Message::Binary(encode_ping(ping_ts).into()))
        .await
        .unwrap();
    ws1.send(Message::Binary(encode_input(1.25, true).into()))
        .await
        .unwrap();

    let mut got_pong = false;
    let mut got_snapshot_1 = false;
    for _ in 0..10 {
        let msg = tokio::time::timeout(Duration::from_secs(2), ws1.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Message::Binary(bytes) = msg {
            match bytes[0] {
                S2C_PONG => {
                    let echoed_ts = u64::from_le_bytes(bytes[1..9].try_into().unwrap());
                    assert_eq!(echoed_ts, ping_ts);
                    got_pong = true;
                }
                S2C_SNAPSHOT => {
                    let viewer_id = u32::from_le_bytes(bytes[9..13].try_into().unwrap());
                    assert_eq!(viewer_id, id1);
                    let total_snakes = u16::from_le_bytes(bytes[18..20].try_into().unwrap());
                    // At least 3 heuristic bots + Alice + Bob.
                    assert!(total_snakes >= 5, "expected >= 5 snakes, got {total_snakes}");
                    got_snapshot_1 = true;
                }
                _ => {}
            }
        }
        if got_pong && got_snapshot_1 {
            break;
        }
    }
    assert!(got_pong, "did not receive S2C_PONG");
    assert!(got_snapshot_1, "did not receive S2C_SNAPSHOT for Alice");

    // Verify Bob also receives a snapshot.
    let msg2 = tokio::time::timeout(Duration::from_secs(2), ws2.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    match msg2 {
        Message::Binary(bytes) => {
            assert_eq!(bytes[0], S2C_SNAPSHOT);
            let viewer_id = u32::from_le_bytes(bytes[9..13].try_into().unwrap());
            assert_eq!(viewer_id, id2);
        }
        other => panic!("expected binary snapshot for Bob, got {other:?}"),
    }

    let _ = ws1.close(None).await;
    let _ = ws2.close(None).await;
    server_h.abort();
    loop_h.abort();
}

async fn read_welcome(
    ws: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
) -> u32 {
    let msg = tokio::time::timeout(Duration::from_secs(2), ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    match msg {
        Message::Binary(bytes) => {
            assert_eq!(bytes[0], S2C_WELCOME);
            u32::from_le_bytes(bytes[1..5].try_into().unwrap())
        }
        other => panic!("expected S2C_WELCOME, got {other:?}"),
    }
}

#[tokio::test]
async fn agent_rest_api_join_state_and_auth_action() {
    let (addr, server_h, loop_h) = spawn_test_server().await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // 1. Join
    let joined: AgentJoinResponse = client
        .post(format!("http://{addr}/api/agent/join"))
        .json(&json!({ "name": "RestBot", "skin_id": 4 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!joined.agent_token.is_empty());
    assert!(joined.snake_id > 0);

    // 2. State
    let state: AgentStateSummary = client
        .get(format!("http://{addr}/api/agent/state/{}", joined.snake_id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(state.alive);
    assert_eq!(state.snake_id, joined.snake_id);
    assert!(state.wall_distance > 0.0);

    // 3. Unauthorized action rejected
    let bad_resp = client
        .post(format!("http://{addr}/api/agent/action"))
        .json(&json!({
            "agent_token": "wrong_token",
            "snake_id": joined.snake_id,
            "target_angle": 0.5,
            "boost": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 4. Authorized action accepted
    let ok_resp: AgentActionResponse = client
        .post(format!("http://{addr}/api/agent/action"))
        .json(&json!({
            "agent_token": joined.agent_token,
            "snake_id": joined.snake_id,
            "target_angle": 0.5,
            "boost": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(ok_resp.accepted);

    server_h.abort();
    loop_h.abort();
}

#[tokio::test]
async fn mcp_jsonrpc_tools_lifecycle() {
    let (addr, server_h, loop_h) = spawn_test_server().await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mcp_url = format!("http://{addr}/mcp");

    // 1. initialize
    let init: JsonRpcResponse = client
        .post(&mcp_url)
        .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(init.error.is_none());
    assert_eq!(init.result.unwrap()["serverInfo"]["name"], "family-slither-server");

    // 2. tools/list
    let list: JsonRpcResponse = client
        .post(&mcp_url)
        .json(&json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tools = list.result.unwrap()["tools"].as_array().unwrap().clone();
    let tool_names: Vec<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(tool_names.contains(&"join_game"));
    assert!(tool_names.contains(&"observe_arena"));
    assert!(tool_names.contains(&"steer_snake"));
    assert!(tool_names.contains(&"get_telemetry"));

    // 3. join_game
    let join_res: JsonRpcResponse = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "join_game", "arguments": { "name": "ClaudeSnake", "skin_id": 7 } }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let join_text = join_res.result.unwrap()["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let join_payload: Value = serde_json::from_str(&join_text).unwrap();
    let snake_id = join_payload["snake_id"].as_u64().unwrap();
    let token = join_payload["agent_token"].as_str().unwrap().to_string();

    // 4. observe_arena
    let obs_res: JsonRpcResponse = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "observe_arena", "arguments": { "snake_id": snake_id } }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let obs_text = obs_res.result.unwrap()["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let obs_payload: Value = serde_json::from_str(&obs_text).unwrap();
    assert_eq!(obs_payload["alive"], true);

    // 5. steer_snake
    let steer_res: JsonRpcResponse = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "steer_snake",
                "arguments": {
                    "agent_token": token,
                    "snake_id": snake_id,
                    "target_angle": -0.75,
                    "boost": false
                }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let steer_text = steer_res.result.unwrap()["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let steer_payload: Value = serde_json::from_str(&steer_text).unwrap();
    assert_eq!(steer_payload["accepted"], true);

    // 6. get_telemetry
    let tel_res: JsonRpcResponse = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": { "name": "get_telemetry", "arguments": {} }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tel_text = tel_res.result.unwrap()["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let tel_payload: Value = serde_json::from_str(&tel_text).unwrap();
    assert!(tel_payload["snakes_alive"].as_u64().unwrap() >= 4);

    server_h.abort();
    loop_h.abort();
}

#[test]
fn missing_onnx_model_falls_back_gracefully() {
    let mut cfg = ServerConfig::default();
    cfg.onnx_model_path = Some(PathBuf::from("/nonexistent/model.onnx"));
    cfg.onnx_bots = 3;
    let state = AppState::new(cfg);
    assert!(state.onnx_runner.lock().unwrap().is_none());
}

#[tokio::test]
async fn embedded_frontend_assets_are_served() {
    let (addr, server_h, loop_h) = spawn_test_server().await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    let resp = client
        .get(format!("http://{addr}/"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert!(content_type.contains("text/html"));

    let html = resp.text().await.unwrap();
    assert!(html.contains("FamilySlither.io"));
    assert!(html.contains("arena-canvas"));

    server_h.abort();
    loop_h.abort();
}

#[tokio::test]
async fn mcp_join_evicts_bot_and_enforces_max_five_agents() {
    let mut cfg = ServerConfig::default();
    cfg.arena.min_bots = 6;
    cfg.arena.max_players = 6;
    cfg.max_mcp_agents = 5;
    let state = AppState::new(cfg);
    let app = build_router(state.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_h = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mcp_url = format!("http://{addr}/mcp");

    // Arena starts full with 6 bots; 5 MCP agents should each evict a bot and join.
    for i in 1..=5 {
        let res: JsonRpcResponse = client
            .post(&mcp_url)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": i,
                "method": "tools/call",
                "params": {
                    "name": "join_game",
                    "arguments": { "name": format!("MCP-{i}"), "skin_id": i }
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(res.error.is_none(), "agent {i} should join: {:?}", res.error);
    }

    // 6th MCP agent must be rejected by the max_mcp_agents = 5 limit.
    let res6: JsonRpcResponse = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "join_game",
                "arguments": { "name": "MCP-6", "skin_id": 6 }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let err = res6.error.expect("6th MCP agent should be rejected");
    assert!(err.message.contains("Max external agents reached"));

    let world = state.world.read().await;
    assert_eq!(world.snakes.len(), 6);
    assert!(
        !world.pellets.is_empty(),
        "evicted bots should have burst into death pellets"
    );

    server_h.abort();
}

#[tokio::test]
async fn mcp_leave_game_removes_snake_and_revokes_token() {
    let (addr, server_h, loop_h) = spawn_test_server().await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mcp_url = format!("http://{addr}/mcp");

    let join_res: JsonRpcResponse = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "join_game",
                "arguments": { "name": "TempAgent", "skin_id": 2 }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let join_text = join_res.result.unwrap()["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let join_payload: Value = serde_json::from_str(&join_text).unwrap();
    let token = join_payload["agent_token"].as_str().unwrap().to_string();
    let snake_id = join_payload["snake_id"].as_u64().unwrap();

    // Cleanly leave_game
    let leave_res: JsonRpcResponse = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "leave_game",
                "arguments": { "agent_token": token, "snake_id": snake_id }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(leave_res.error.is_none());
    let leave_text = leave_res.result.unwrap()["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let leave_payload: Value = serde_json::from_str(&leave_text).unwrap();
    assert_eq!(leave_payload["left"], true);
    assert_eq!(leave_payload["removed"], true);

    // Token must now be revoked so further steer_snake calls fail with Unauthorized
    let steer_res: JsonRpcResponse = client
        .post(&mcp_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "steer_snake",
                "arguments": { "agent_token": token, "snake_id": snake_id, "target_angle": 0.5 }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(steer_res.error.is_some());

    server_h.abort();
    loop_h.abort();
}

#[tokio::test]
async fn highscores_persist_and_serve_over_api() {
    let tmp_path = std::env::temp_dir().join(format!(
        "family_slither_hs_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_path);

    let mut cfg = ServerConfig::default();
    cfg.highscores_path = Some(tmp_path.clone());
    let state = AppState::new(cfg);
    state.highscores.lock().unwrap().record("Alice", 412.6, 4, 145);
    state.highscores.lock().unwrap().record("Bob", 250.0, 2, 90);

    let app = build_router(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_h = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let body: Value = client
        .get(format!("http://{addr}/api/highscores"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["top_length"][0]["name"], "Alice");
    assert_eq!(body["top_length"][0]["mass"], 413);
    assert_eq!(body["top_kills"][0]["kills"], 4);
    assert!(tmp_path.exists());

    // Reload from disk to verify persistence
    let reloaded = slither_server::highscores::HighScores::load(Some(tmp_path.clone()));
    assert_eq!(reloaded.snapshot().top_length[0].name, "Alice");

    let _ = std::fs::remove_file(&tmp_path);
    server_h.abort();
}

#[tokio::test]
async fn first_human_join_resets_arena_while_second_human_preserves_match() {
    let mut cfg = ServerConfig::default();
    cfg.arena.min_bots = 4;
    cfg.arena.max_players = 4;
    let state = AppState::new(cfg);

    // Advance the bot-only world and fatten a bot so we can verify reset clears it.
    {
        let mut w = state.world.write().await;
        for _ in 0..30 {
            w.tick();
        }
        if let Some(bot) = w.snakes.first_mut() {
            bot.mass = 500.0;
        }
        assert!(w.tick >= 30);
    }

    let app = build_router(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_h = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Human 1 joins an arena with 0 humans -> must reset tick to 0 and bots back to initial_mass.
    let (mut ws1, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws"))
        .await
        .unwrap();
    ws1.send(Message::Binary(encode_join("Player1", 0, false).into()))
        .await
        .unwrap();
    let welcome1 = ws1.next().await.unwrap().unwrap();
    assert_eq!(welcome1.into_data()[0], S2C_WELCOME);

    {
        let w = state.world.read().await;
        assert_eq!(w.tick, 0, "arena tick should reset when first human joins");
        assert!(
            w.snakes.iter().all(|s| s.mass <= w.config.initial_mass + 1.0),
            "all bots should be reset to initial mass"
        );
    }

    // Advance match while Player1 is alive, then have Player2 join -> must NOT reset!
    {
        let mut w = state.world.write().await;
        for _ in 0..15 {
            w.tick();
        }
    }
    let (mut ws2, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws"))
        .await
        .unwrap();
    ws2.send(Message::Binary(encode_join("Player2", 1, false).into()))
        .await
        .unwrap();
    let welcome2 = ws2.next().await.unwrap().unwrap();
    assert_eq!(welcome2.into_data()[0], S2C_WELCOME);

    {
        let w = state.world.read().await;
        assert!(
            w.tick >= 15,
            "second human joining must NOT reset an active human match"
        );
    }

    server_h.abort();
}

#[tokio::test]
async fn two_humans_die_and_rejoin_never_collide_snake_ids_or_hijack_control() {
    let mut cfg = ServerConfig::default();
    cfg.arena.min_bots = 4;
    cfg.arena.max_players = 6;
    let state = AppState::new(cfg);

    let app = build_router(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_h = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Helper to extract snake_id from S2C_WELCOME frame.
    fn parse_welcome_id(frame: &[u8]) -> u32 {
        assert_eq!(frame[0], S2C_WELCOME);
        u32::from_le_bytes(frame[1..5].try_into().unwrap())
    }

    // 1. Player 1 & Player 2 both join.
    let (mut ws1, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws"))
        .await
        .unwrap();
    ws1.send(Message::Binary(encode_join("Son1", 0, false).into()))
        .await
        .unwrap();
    let id1_first = parse_welcome_id(&ws1.next().await.unwrap().unwrap().into_data());

    let (mut ws2, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws"))
        .await
        .unwrap();
    ws2.send(Message::Binary(encode_join("Son2", 1, false).into()))
        .await
        .unwrap();
    let id2_first = parse_welcome_id(&ws2.next().await.unwrap().unwrap().into_data());
    assert_ne!(id1_first, id2_first);

    // 2. Both players die (simulate removing both snakes as deaths).
    {
        let mut w = state.world.write().await;
        w.kill_snake_as_death(id1_first);
        w.kill_snake_as_death(id2_first);
    }

    // 3. Player 2 rejoins first (other_humans == 0 -> triggers arena reset!).
    //    Previously, World::new() reset next_snake_id back to 1, giving Player 2
    //    the EXACT same SnakeId as Player 1's old snake!
    ws2.send(Message::Binary(encode_join("Son2", 1, false).into()))
        .await
        .unwrap();
    let id2_second = parse_welcome_id(&ws2.next().await.unwrap().unwrap().into_data());
    assert!(
        id2_second > id1_first && id2_second > id2_first,
        "SnakeId must remain strictly monotonic across arena resets (got {id2_second}, old were {id1_first}, {id2_first})"
    );

    // 4. Player 1 sends stale input while dead, then rejoins -> must NOT hijack or delete Player 2!
    let p2_angle_before = {
        let w = state.world.read().await;
        w.get_snake(id2_second).unwrap().target_angle
    };
    ws1.send(Message::Binary(encode_input(1.2345, true).into()))
        .await
        .unwrap();
    ws1.send(Message::Binary(encode_join("Son1", 0, false).into()))
        .await
        .unwrap();
    let id1_second = parse_welcome_id(&ws1.next().await.unwrap().unwrap().into_data());

    assert_ne!(id1_second, id2_second);
    {
        let w = state.world.read().await;
        let p2 = w
            .get_snake(id2_second)
            .expect("Player 2 must still be alive after Player 1 rejoins");
        assert!(
            (p2.target_angle - p2_angle_before).abs() < 1e-4,
            "Player 1 stale input must never steer Player 2"
        );
        assert!(w.get_snake(id1_second).is_some());
    }

    server_h.abort();
}
