
import os
import json
from openai import OpenAI

os.environ["TOKENIZERS_PARALLELISM"] = "false"



# Load configuration
with open("config.json", mode="r") as json_file:
    config_data = json.load(json_file)

# Initialize OpenAI client
client = OpenAI(api_key=config_data.get("openai-secret-key"))



context = "You are a customer success employee at a large car dealership."
question = "What's the key to customer satisfaction?"

chat_response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "system", "content": context},
        {"role": "user", "content": question},
    ],
    temperature=0,
    n=1,
)

print(chat_response.choices[0].message.content)