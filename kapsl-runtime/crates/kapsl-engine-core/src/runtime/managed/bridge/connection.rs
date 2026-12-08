//! A connector that reports when the asynchronous client opens and
//! closes a connection.

use crate::runtime::managed::bridge::ManagedVllmBridgeTelemetry;
use hyper::client::connect::{Connected, Connection};
use hyper::client::HttpConnector;
use hyper::Uri;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;

#[derive(Clone)]
pub(super) struct InstrumentedConnector {
    pub(super) inner: HttpConnector,
    pub(super) telemetry: Option<Arc<ManagedVllmBridgeTelemetry>>,
}

impl hyper::service::Service<Uri> for InstrumentedConnector {
    type Response = InstrumentedConnection;
    type Error = <HttpConnector as hyper::service::Service<Uri>>::Error;
    type Future =
        Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send + 'static>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, uri: Uri) -> Self::Future {
        if let Some(telemetry) = &self.telemetry {
            telemetry.connection_attempt();
        }
        let connecting = self.inner.call(uri);
        let telemetry = self.telemetry.clone();
        Box::pin(async move {
            let inner = connecting.await?;
            if let Some(telemetry) = &telemetry {
                telemetry.connection_opened();
            }
            Ok(InstrumentedConnection { inner, telemetry })
        })
    }
}

pub(super) struct InstrumentedConnection {
    inner: TcpStream,
    telemetry: Option<Arc<ManagedVllmBridgeTelemetry>>,
}

impl AsyncRead for InstrumentedConnection {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buffer)
    }
}

impl AsyncWrite for InstrumentedConnection {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &[u8],
    ) -> Poll<Result<usize, std::io::Error>> {
        Pin::new(&mut self.inner).poll_write(cx, buffer)
    }

    fn poll_flush(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<(), std::io::Error>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<(), std::io::Error>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

impl Connection for InstrumentedConnection {
    fn connected(&self) -> Connected {
        self.inner.connected()
    }
}

impl Drop for InstrumentedConnection {
    fn drop(&mut self) {
        if let Some(telemetry) = &self.telemetry {
            telemetry.connection_closed();
        }
    }
}
