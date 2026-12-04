// OpenClaw plugin that replaces the agent's system prompt with a short one.
//
// OpenClaw's own agent prompt is about 7,600 characters (about 1,600 tokens) of
// instructions for tools, messaging and updates. The models this repository
// serves cannot call tools and have a 4,096-token window, so that prompt would
// fill much of the window with instructions they cannot use. No config setting
// removes it, so this hook supplies the prompt instead.
//
// The text comes from the plugin's config (systemPrompt), which the launcher
// fills from system_prompt.txt. Two details matter and both fail silently:
// the entry must be built with definePluginEntry (a plain exported object is
// ignored), and the plugin's config entry must set
// hooks.allowConversationAccess to true, or OpenClaw skips the hook.
import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";

// Used only when the launcher passes no text.
const DEFAULT_PROMPT = "You are a helpful assistant.";

export default definePluginEntry({
  id: "lean-prompt",
  name: "Lean prompt",
  description: "Replaces the agent system prompt with a short one.",
  // Registers one hook that returns the replacement system prompt on every turn.
  register(api) {
    const configured = api.pluginConfig && api.pluginConfig.systemPrompt;
    const text = configured || DEFAULT_PROMPT;
    api.on("before_prompt_build", () => ({ systemPrompt: text }));
  },
});
