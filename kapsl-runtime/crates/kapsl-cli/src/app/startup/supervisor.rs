//! Ownership and shutdown coordination for long-lived runtime tasks.

use crate::transport::native::RuntimeTransport;
use crate::DynError;
use kapsl_engine_core::runtime::resources::{RuntimeMonitor, RuntimeResources};
use kapsl_http::server::HttpServerHandle;
use std::sync::Arc;

/// All process-scoped serving tasks that must terminate together.
pub(crate) struct RuntimeSupervisor {
    pub(crate) transport: RuntimeTransport,
    pub(crate) kv_control_task: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
    pub(crate) http_server: HttpServerHandle,
    #[cfg(feature = "grpc-server")]
    pub(crate) grpc_server: Option<kapsl_grpc::GrpcServerHandle>,
    pub(crate) monitor: RuntimeMonitor,
    pub(crate) autoscaler_task: tokio::task::JoinHandle<()>,
    /// Does nothing until some model has an idle timeout.
    pub(crate) idle_unload_task: tokio::task::JoinHandle<()>,
    /// Frees memory for refused KV growth and, when enabled, under pressure.
    pub(crate) memory_reclaim_task: tokio::task::JoinHandle<()>,
    pub(crate) resources: Arc<RuntimeResources>,
    #[cfg(feature = "mcp-server")]
    pub(crate) mcp_server: Option<kapsl_mcp::McpServerHandle>,
}

impl RuntimeSupervisor {
    pub(crate) async fn run(self) -> Result<(), DynError> {
        let Self {
            transport,
            mut kv_control_task,
            mut http_server,
            #[cfg(feature = "grpc-server")]
            mut grpc_server,
            monitor,
            autoscaler_task,
            idle_unload_task,
            memory_reclaim_task,
            resources,
            #[cfg(feature = "mcp-server")]
            mut mcp_server,
        } = self;

        let mut transport_task = Box::pin(transport.run());
        let mut shutdown_signal = Box::pin(runtime_shutdown_signal());
        let mut kv_control_exit = Box::pin(async {
            match kv_control_task.as_mut() {
                Some(task) => Some(task.await),
                None => std::future::pending().await,
            }
        });
        #[cfg(feature = "mcp-server")]
        let mut mcp_exit = Box::pin(async {
            match mcp_server.as_mut() {
                Some(server) => Some(match server.wait().await {
                    Ok(Ok(())) => "MCP server stopped unexpectedly".to_string(),
                    Ok(Err(error)) => format!("MCP server failed: {error}"),
                    Err(error) => format!("MCP server task failed: {error}"),
                }),
                None => std::future::pending().await,
            }
        });
        #[cfg(not(feature = "mcp-server"))]
        let mut mcp_exit = Box::pin(std::future::pending::<Option<String>>());

        let mut grpc_exit = Box::pin(async {
            #[cfg(feature = "grpc-server")]
            if let Some(server) = grpc_server.as_mut() {
                return Some(server.wait().await);
            }
            std::future::pending::<Option<std::io::Result<()>>>().await
        });

        let outcome = tokio::select! {
            result = &mut grpc_exit => {
                let message = match result.expect("pending gRPC future cannot complete") {
                    Ok(()) => "gRPC server stopped unexpectedly".to_string(),
                    Err(error) => format!("gRPC server failed: {error}"),
                };
                Err(message.into())
            }
            result = &mut transport_task => {
                result.map_err(|error| Box::new(error) as DynError)
            }
            result = &mut kv_control_exit => {
                let message = match result.expect("pending KV future cannot complete") {
                    Ok(Ok(())) => "KV control listener stopped unexpectedly".to_string(),
                    Ok(Err(error)) => format!("KV control listener failed: {error}"),
                    Err(error) => format!("KV control listener task failed: {error}"),
                };
                Err(message.into())
            }
            result = http_server.wait() => {
                let message = match result {
                    Ok(()) => "HTTP server stopped unexpectedly".to_string(),
                    Err(error) => format!("HTTP server task failed: {error}"),
                };
                Err(message.into())
            }
            message = &mut mcp_exit => {
                Err(message.expect("pending MCP future cannot complete").into())
            }
            signal = &mut shutdown_signal => {
                let signal = signal?;
                log::info!("Received {signal}; shutting down managed backends");
                shutdown_managed_backends(&resources)
            }
        };

        // Release futures borrowing task handles before coordinated cleanup.
        drop(grpc_exit);
        #[cfg(feature = "grpc-server")]
        if let Some(server) = grpc_server.as_mut() {
            server.shutdown().await;
        }
        drop(kv_control_exit);
        drop(mcp_exit);
        drop(transport_task);
        if let Some(task) = kv_control_task {
            task.abort();
            let _ = task.await;
        }
        http_server.abort();
        #[cfg(feature = "mcp-server")]
        if let Some(server) = mcp_server {
            server.abort();
        }
        monitor.abort();
        autoscaler_task.abort();
        idle_unload_task.abort();
        memory_reclaim_task.abort();
        outcome
    }
}

#[cfg(unix)]
async fn runtime_shutdown_signal() -> Result<&'static str, std::io::Error> {
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        result = tokio::signal::ctrl_c() => {
            result?;
            Ok("SIGINT")
        }
        _ = terminate.recv() => Ok("SIGTERM"),
    }
}

#[cfg(not(unix))]
async fn runtime_shutdown_signal() -> Result<&'static str, std::io::Error> {
    tokio::signal::ctrl_c().await?;
    Ok("interrupt")
}

fn shutdown_managed_backends(resources: &RuntimeResources) -> Result<(), DynError> {
    // Stop every deployment before reporting, so one failed fence does not
    // leave another backend's children running.
    let mut failures = Vec::new();
    for deployment in resources.managed_servers().into_iter().rev() {
        match deployment.shutdown_all() {
            Ok(stopped) if stopped > 0 => log::info!(
                "Stopped {stopped} managed {} runtime(s) during core shutdown",
                deployment.name()
            ),
            Ok(_) => {}
            Err(error) => failures.push(format!("{}: {error}", deployment.name())),
        }
    }
    for host in resources.pack_hosts().into_iter().rev() {
        let mode = host.execution_mode().as_str();
        match host.shutdown_all() {
            Ok(stopped) if stopped > 0 => {
                log::info!("Stopped {stopped} {mode} pack runtime(s) during core shutdown")
            }
            Ok(_) => {}
            Err(error) => failures.push(format!("{mode} packs: {error}")),
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!("managed backend shutdown failed: {}", failures.join("; ")).into())
    }
}
