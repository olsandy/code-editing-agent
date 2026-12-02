from collections.abc import Callable
from openai import OpenAI

class Agent:
    def __init__(self, client: OpenAI, get_user_message: Callable[[], str]) -> None:
        self.client = client
        self.get_user_message = get_user_message
    
    def run_inference(self, conversation: list[str]):
        return self.client.responses.create(model="gpt-6.2-sol", input=conversation)


def run(agent: Agent):
    conversation = []
    print("Chat with ChatGPT (use Ctrl + C to quit)")

    while True:
        try:
            user_input = agent.get_user_message()
        except EOFError:
            break

        conversation.append({"role": "user", "content": user_input})
        response = agent.run_inference(conversation)
        if response.error is not None:
            return response.error
        
        conversation.append({"role": "assistant", "content": response.output_text})
        print("ChatGPT: ", response.output_text)


if __name__ == '__main__':
    client = OpenAI()
    def get_user_message():
        return input("You: ")
    
    agent = Agent(client, get_user_message)
    try:
        err = run(agent)
        if err is not None:
            print("Error:", err.message)
    except KeyboardInterrupt:
        print("\n* Exiting.")
