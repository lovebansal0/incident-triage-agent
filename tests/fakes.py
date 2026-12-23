"""A chat client that replays a script, so the agent loop can be tested without a model.

Semantic Kernel still does everything else for real: it reads the scripted tool calls,
invokes the plugins and feeds their output back before asking for the next message.

What the fake records, so that tests can check what a model would have been shown:
    tool_results    every tool result that appeared in the conversation
    requests        the text of the newest message at each call (the prompt of that turn)
    history_sizes   how many messages the conversation held at each call

A scripted step may also be an exception. It is raised instead of answered, which is how a
real connector reports a call the service refused or never received.
"""
import json
from typing import Any, ClassVar

from semantic_kernel.connectors.ai.chat_completion_client_base import ChatCompletionClientBase
from semantic_kernel.connectors.ai.completion_usage import CompletionUsage
from semantic_kernel.contents import ChatMessageContent, FunctionCallContent, FunctionResultContent
from semantic_kernel.contents.utils.author_role import AuthorRole


class ScriptedChat(ChatCompletionClientBase):
    SUPPORTS_FUNCTION_CALLING: ClassVar[bool] = True
    script: list[Any]
    tool_results: list[str] = []
    requests: list[str] = []
    history_sizes: list[int] = []

    async def _inner_get_chat_message_contents(self, chat_history, settings):
        for message in chat_history.messages:
            for item in message.items:
                if isinstance(item, FunctionResultContent) and str(item.result) not in self.tool_results:
                    self.tool_results.append(str(item.result))
        self.requests.append(str(chat_history.messages[-1].content))
        self.history_sizes.append(len(chat_history.messages))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return [step]


def scripted(*script, model: str = "scripted") -> ScriptedChat:
    """A fresh scripted model that will give these answers in order."""
    return ScriptedChat(ai_model_id=model, script=list(script), tool_results=[], requests=[], history_sizes=[])


def _with_usage(message: ChatMessageContent, usage: tuple[int, int] | None) -> ChatMessageContent:
    if usage:
        message.metadata["usage"] = CompletionUsage(prompt_tokens=usage[0], completion_tokens=usage[1])
    return message


def tool_call(call_id: int, name: str, usage: tuple[int, int] | None = None, **arguments) -> ChatMessageContent:
    """A model turn that asks for a tool. `usage` is (input tokens, output tokens) as an API would report."""
    return _with_usage(ChatMessageContent(role=AuthorRole.ASSISTANT, items=[
        FunctionCallContent(id=f"call_{call_id}", name=name, arguments=json.dumps(arguments))]), usage)


def answer(text: str, usage: tuple[int, int] | None = None) -> ChatMessageContent:
    """A model turn that answers with text."""
    return _with_usage(ChatMessageContent(role=AuthorRole.ASSISTANT, content=text), usage)
