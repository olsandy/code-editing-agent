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


def resolve_workspace_path(path: str) -> Path:
    file_path = Path(path)
    if file_path.anchor:
        raise ValueError("Expected a path relative to the working directory.")

    working_directory = Path.cwd().resolve()
    resolved_path = (working_directory / file_path).resolve()
    if not resolved_path.is_relative_to(working_directory):
        raise ValueError("The path must stay inside the working directory.")

    return resolved_path


def read_file(path: str) -> str:
    return resolve_workspace_path(path).read_text(encoding="utf-8")


LIST_FILES_TOOL = FunctionTool(
    name="list_files",
    strict=False,
    description="List files and directories at a given path. If no path is provided, lists files in the current directory.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Optional relative path to list files from. Defaults to current directory if not provided.",
            },
        },
        "additionalProperties": False,
    },
    type="function",
)


def list_files(path: str | None = None) -> str:
    directory = resolve_workspace_path("." if path is None else path)
    entries = [
        entry.name + ("/" if entry.is_dir() else "") for entry in directory.iterdir()
    ]
    return json.dumps(sorted(entries), ensure_ascii=False)


EDIT_FILE_TOOL = FunctionTool(
    name="edit_file",
    strict=False,
    description="""Make edits to a text file.

Replaces 'old_str' with 'new_str' in the given file. 'old_str' and 'new_str' MUST be different from each other.

If the file specified with path doesn't exist, it will be created.""",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "The path to the file.",
            },
            "old_str": {
                "type": "string",
                "description": "Text to search for - must match exactly and must only have one match exactly",
            },
            "new_str": {
                "type": "string",
                "description": "Text to replace old_str with",
            },
        },
        "required": ["path", "old_str", "new_str"],
        "additionalProperties": False,
    },
    type="function",
)


def edit_file(path: str, old_str: str, new_str: str) -> str:
    file_path = resolve_workspace_path(path)
    if not isinstance(old_str, str) or not isinstance(new_str, str):
        raise TypeError("old_str and new_str must be strings.")
    if old_str == new_str:
        raise ValueError("old_str and new_str must differ.")

    replacement = new_str.encode("utf-8")
    try:
        contents = file_path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("xb") as file:
            file.write(replacement)
        return f"Created {path}."

    start = contents.find(old_str)
    if start == -1:
        raise ValueError("old_str was not found in the file.")
    if contents.find(old_str, start + 1) != -1:
        raise ValueError("old_str matches more than once in the file.")

    updated = contents.replace(old_str, new_str, 1)
    file_path.write_bytes(updated.encode("utf-8"))
    return f"Edited {path}."


TOOLS = [READ_FILE_TOOL, LIST_FILES_TOOL, EDIT_FILE_TOOL]
TOOL_HANDLERS = {"read_file": read_file, "list_files": list_files, "edit_file": edit_file}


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

            handler = TOOL_HANDLERS.get(item.name)
            if handler is not None:
                print(
                    f"\u001b[92mtool\u001b[0m: {item.name}({item.arguments})",
                    flush=True,
                )
                try:
                    tool_result = handler(**json.loads(item.arguments))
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
