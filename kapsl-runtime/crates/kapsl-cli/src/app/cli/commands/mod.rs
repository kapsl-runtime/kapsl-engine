//! Schemas for commands that do not start the inference runtime, the client
//! side of the commands that manage models in a running runtime, the
//! `build`, `push`, `pull` and `login` commands over the packaging feature,
//! and the questions of the guided `build` and `run`.

mod backend_client;
mod backends;
mod chat;
mod extension_client;
mod extensions;
mod guided;
mod model_choice;
mod model_client;
mod model_list;
mod model_show;
mod models;
mod pack_runner;
mod package_build;
mod package_build_flow;
mod package_login;
mod package_output;
mod package_transfer;
mod packages;
mod run_flow;
mod runtime_client;
mod serving_backend;
#[cfg(test)]
mod test_support;
mod try_model;

pub(crate) use backend_client::{execute_backend_command, execute_bundle_command};
pub(crate) use backends::*;
pub(crate) use chat::{execute_chat_command, ChatCommandArgs};
pub(crate) use extension_client::*;
pub(crate) use extensions::*;
pub(crate) use guided::may_ask;
pub(crate) use model_client::*;
pub(crate) use model_list::execute_list_command;
pub(crate) use model_show::{execute_show_command, ShowCommandArgs};
pub(crate) use models::*;
pub(crate) use pack_runner::{execute_pack_runner_command, PackRunnerCommandArgs};
pub(crate) use package_build::execute_build_command;
pub(crate) use package_login::execute_login_command;
pub(crate) use package_transfer::{execute_pull_command, execute_push_command};
pub(crate) use packages::*;
pub(crate) use run_flow::guide_run;
pub(crate) use serving_backend::ServingBackendArg;
pub(crate) use try_model::{execute_try_command, TryCommandArgs};
