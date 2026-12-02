import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from openai import OpenAI
from openai.types.responses import FunctionTool, ResponseInputParam

READ_FILE_TOOL = FunctionTool(
    name="read_file",
    description="Read the contents of a given relative file path. Use this when you want to see what's inside a file. Do not use this with directory names.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "The relative path of a file in the working directory.",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    type="function",
)


def read_file(path: str) -> str:
    file_path = Path(path)
    if file_path.anchor:
        raise ValueError("Expected a path relative to the working directory.")

    working_directory = Path.cwd().resolve()
    resolved_path = (working_directory / file_path).resolve()
    if not resolved_path.is_relative_to(working_directory):
        raise ValueError("The path must stay inside the working directory.")

    return resolved_path.read_text(encoding="utf-8")


TOOLS = [READ_FILE_TOOL]


class Agent:
    def __init__(
        self,
        client: OpenAI,
        get_user_message: Callable[[], str],
        tools: list[FunctionTool],
    ) -> None:
        self.client = client
        self.get_user_message = get_user_message
        self.tools = tools

    def run_inference(self, conversation: ResponseInputParam):
        return self.client.responses.create(
            model="gpt-6.2-sol",
            input=conversation,
            tools=self.tools,
            instructions="Before calling a tool, briefly tell the user what you're about to do.",
        )


def run(agent: Agent):
    conversation: ResponseInputParam = []
    print("Chat with ChatGPT (use Ctrl + C to quit)")

    read_user_input = True
    while True:
        if read_user_input:
            try:
                user_input = agent.get_user_message()
            except EOFError:
                break
            conversation.append({"role": "user", "content": user_input})

        response = agent.run_inference(conversation)
        if response.error is not None:
            return response.error

        # Send the original call items back alongside their results.
        conversation.extend(
            cast(ResponseInputParam, [item.to_dict() for item in response.output])
        )

        read_user_input = True
        for item in response.output:
            if item.type == "message":
                output_text = "".join(
                    content.text
                    for content in item.content
                    if content.type == "output_text" and content.text
                )
                if output_text:
                    print(f"\u001b[93mChatGPT\u001b[0m: {output_text}", flush=True)
                continue

            if item.type != "function_call":
                continue

            if item.name == "read_file":
                print(
                    f"\u001b[92mtool\u001b[0m: {item.name}({item.arguments})",
                    flush=True,
                )
                try:
                    tool_result = read_file(**json.loads(item.arguments))
                except (OSError, TypeError, ValueError) as error:
                    tool_result = f"Error: {error}"
            else:
                tool_result = f"Error: Unknown tool {item.name!r}."

            conversation.append(
                {
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": tool_result,
                }
            )
            read_user_input = False


def main():
    client = OpenAI()
    tools = TOOLS

    def get_user_message():
        return input("\u001b[94mYou\u001b[0m: ")

    agent = Agent(client, get_user_message, tools)
    try:
        err = run(agent)
        if err is not None:
            print("Error:", err.message)
    except KeyboardInterrupt:
        print("\n* Exiting.")


if __name__ == "__main__":
    main()
