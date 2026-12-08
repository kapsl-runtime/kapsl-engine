//! The conversation a chat session sends with every turn.
//!
//! `/v1/chat/completions` is stateless, so the client keeps the history and
//! resends it. A conversation belongs to one model: switching models starts
//! a new one, because another model was never part of the earlier turns.

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct Message {
    pub(super) role: Role,
    pub(super) content: String,
}

impl Message {
    fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

#[derive(Debug)]
pub(super) struct Conversation {
    model: String,
    system: Option<String>,
    turns: Vec<Message>,
}

impl Conversation {
    pub(super) fn new(model: impl Into<String>, system: Option<String>) -> Self {
        Self {
            model: model.into(),
            system: system.filter(|text| !text.trim().is_empty()),
            turns: Vec::new(),
        }
    }

    pub(super) fn model(&self) -> &str {
        &self.model
    }

    pub(super) fn system(&self) -> Option<&str> {
        self.system.as_deref()
    }

    /// Number of completed and pending user/assistant messages.
    pub(super) fn turn_count(&self) -> usize {
        self.turns.len()
    }

    /// The messages for the next request: the system prompt first, then the
    /// turns in order.
    pub(super) fn messages(&self) -> Vec<Message> {
        self.system
            .iter()
            .map(|text| Message::new(Role::System, text.clone()))
            .chain(self.turns.iter().cloned())
            .collect()
    }

    pub(super) fn push_user(&mut self, text: impl Into<String>) {
        self.turns.push(Message::new(Role::User, text));
    }

    /// Records the reply, including a reply the person stopped part-way:
    /// the next turn then matches what was on the screen. An empty reply
    /// takes back its question instead, so user and assistant turns keep
    /// alternating, as chat templates expect.
    pub(super) fn push_assistant(&mut self, text: impl Into<String>) {
        let text = text.into();
        if text.is_empty() {
            self.discard_unanswered();
        } else {
            self.turns.push(Message::new(Role::Assistant, text));
        }
    }

    /// Takes back the last user message after its request failed, so the
    /// history never holds a question nobody answered.
    pub(super) fn discard_unanswered(&mut self) {
        if self
            .turns
            .last()
            .is_some_and(|message| message.role == Role::User)
        {
            self.turns.pop();
        }
    }

    /// Forgets the turns; the model and the system prompt stay.
    pub(super) fn reset(&mut self) {
        self.turns.clear();
    }

    /// Talks to another model from now on, in a new conversation.
    pub(super) fn switch_model(&mut self, model: impl Into<String>) {
        self.model = model.into();
        self.turns.clear();
    }

    /// Replaces the system prompt (`None` removes it). The turns stay, so the
    /// new instructions apply to the conversation so far.
    pub(super) fn set_system(&mut self, system: Option<String>) {
        self.system = system.filter(|text| !text.trim().is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::{Conversation, Message, Role};

    fn roles(conversation: &Conversation) -> Vec<Role> {
        conversation
            .messages()
            .iter()
            .map(|message| message.role)
            .collect()
    }

    #[test]
    fn the_system_prompt_leads_every_request() {
        let mut conversation = Conversation::new("qwen", Some("be brief".to_string()));
        conversation.push_user("hi");
        conversation.push_assistant("hello");
        conversation.push_user("again");
        assert_eq!(
            roles(&conversation),
            vec![Role::System, Role::User, Role::Assistant, Role::User]
        );
        assert_eq!(
            conversation.messages()[0],
            Message {
                role: Role::System,
                content: "be brief".to_string()
            }
        );
    }

    #[test]
    fn a_blank_system_prompt_is_no_system_prompt() {
        let mut conversation = Conversation::new("qwen", Some("  ".to_string()));
        assert_eq!(conversation.system(), None);
        conversation.set_system(Some("terse".to_string()));
        assert_eq!(conversation.system(), Some("terse"));
        conversation.set_system(None);
        assert!(conversation.messages().is_empty());
    }

    #[test]
    fn a_failed_request_takes_back_only_its_question() {
        let mut conversation = Conversation::new("qwen", None);
        conversation.push_user("one");
        conversation.push_assistant("first");
        conversation.push_user("two");
        conversation.discard_unanswered();
        assert_eq!(conversation.turn_count(), 2);
        conversation.discard_unanswered();
        assert_eq!(conversation.turn_count(), 2, "an answered turn stays");
    }

    #[test]
    fn an_empty_reply_takes_back_its_question() {
        let mut conversation = Conversation::new("qwen", None);
        conversation.push_user("one");
        conversation.push_assistant("first");
        conversation.push_user("two");
        conversation.push_assistant("");
        assert_eq!(roles(&conversation), vec![Role::User, Role::Assistant]);
    }

    #[test]
    fn switching_models_starts_over_but_keeps_the_system_prompt() {
        let mut conversation = Conversation::new("qwen", Some("be brief".to_string()));
        conversation.push_user("hi");
        conversation.push_assistant("hello");
        conversation.switch_model("coder");
        assert_eq!(conversation.model(), "coder");
        assert_eq!(roles(&conversation), vec![Role::System]);
    }

    #[test]
    fn reset_keeps_model_and_system_prompt() {
        let mut conversation = Conversation::new("qwen", Some("be brief".to_string()));
        conversation.push_user("hi");
        conversation.reset();
        assert_eq!(conversation.model(), "qwen");
        assert_eq!(roles(&conversation), vec![Role::System]);
    }

    #[test]
    fn roles_serialize_as_the_openai_names() {
        let json = serde_json::to_string(&Message {
            role: Role::Assistant,
            content: "x".to_string(),
        })
        .expect("message serializes");
        assert_eq!(json, r#"{"role":"assistant","content":"x"}"#);
    }
}
