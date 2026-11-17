#!/usr/bin/env python3

import os

from llama_cpp import Llama
from tasks import DABstep

from dotenv import load_dotenv
load_dotenv()

# 1. Load DABStep dataset tasks split from Hugging Face via our wrapper class
print("Loading DABStep dataset ('tasks' split)...")
dataset = DABstep(split="tasks")
print(f"Successfully loaded {len(dataset)} evaluation rows.")

# 2. Extract a sample data science problem from the dataset
sample = dataset[0]
print("\n--- Sample DABStep Row Keys ---")
print(list(sample.keys()))

question_text = sample.get("question", sample.get("prompt", str(sample)))
print(f"\n[Sample Question Preview]:\n{question_text[:400]}...")

# 3. Pull and initialize pretrained MoE SLM from Hugging Face Hub using Llama.from_pretrained
model_repo = os.environ.get("MOE_MODEL_REPO") or "Qwen/Qwen1.5-MoE-A2.7B-Chat-GGUF"
model_file = os.environ.get("MOE_MODEL_FILE") or "qwen1.5-moe-a2.7b-chat-q4_k_m.gguf"

print(f"\nPulling/Loading model from Hub repo '{model_repo}' ({model_file})...")
llm = Llama.from_pretrained(
    repo_id=model_repo,
    filename=model_file,
    n_ctx=4096,
    n_gpu_layers=-1,  # Offload layers to GPU if available
    verbose=False
)

# 4. Format prompt and generate evaluation response
system_prompt = (
    "You are an expert data science agent. Analyze the provided problem description, "
    "write out your reasoning step-by-step, and provide the final solution or answer."
)
prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{question_text}<|im_end|>\n<|im_start|>assistant\n"

print("\nGenerating model response...")
output = llm(
    prompt,
    max_tokens=1024,
    temperature=0.1,
    stop=["<|im_end|>"]
)

answer = output["choices"][0]["text"].strip()

print("\n--- Model Evaluation Output ---")
print(answer)
print("-------------------------------")

############################
#  Getting Started         #
############################
#
# # custom chat handler(s) to load certain model
# from llama_cpp.llama_chat_format import Llava15ChatHandler
# from llama_cpp.llama_chat_format import MoondreamChatHandler

# # speculative decoding to allow model to generate completions based on a draft model
# from llama_cpp.llama_speculative import LlamaPromptLookupDecoding


# # basic text completion

# lm = Llama(
#     model_path=""
# )
# out = lm(
#     "insert prompt",
#     max_tokens=32,
#     stop=["Q:", "\n"], # Stop generating just before the model would generate a new question
#     echo=True
# )


# # inference from pretrained models

# slm = Llama.from_pretrained(
#     repo_id="",
#     filename="",
#     verbose=False
# )



# # interface for chat completion

# lm = Llama(
#       model_path="path/to/llama-2/llama-model.gguf",
#       chat_format="llama-2"
# )
# lm.create_chat_completion(
#       messages = [
#           {"role": "system", "content": "You are an assistant who perfectly describes images."},
#           {
#               "role": "user",
#               "content": "Describe this image in detail please."
#           }
#       ]
# )

# # JSON mode

# lm.create_chat_completion(
#     messages=[
#         {
#             "role": "system",
#             "content": "You are a helpful assistant that outputs in JSON.",
#         },
#         {"role": "user", "content": "Who won the world series in 2020"},
#     ],
#     response_format={
#         "type": "json_object",
#     },
#     temperature=0.7,
# )

# # JSON schema mode

# lm.create_chat_completion(
#     messages=[
#         {
#             "role": "system",
#             "content": "You are a helpful assistant that outputs in JSON.",
#         },
#         {"role": "user", "content": "Who won the world series in 2020"},
#     ],
#     response_format={
#         "type": "json_object",
#         "schema": {
#             "type": "object",
#             "properties": {"team_name": {"type": "string"}},
#             "required": ["team_name"],
#         },
#     },
#     temperature=0.7,
# )


# # function calling

# lm = Llama(model_path="path/to/chatml/llama-model.gguf", chat_format="chatml-function-calling")
# lm.create_chat_completion(
#       messages = [
#         {
#           "role": "system",
#           "content": "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. The assistant calls functions with appropriate input when necessary"

#         },
#         {
#           "role": "user",
#           "content": "Extract Jason is 25 years old"
#         }
#       ],
#       tools=[{
#         "type": "function",
#         "function": {
#           "name": "UserDetail",
#           "parameters": {
#             "type": "object",
#             "title": "UserDetail",
#             "properties": {
#               "name": {
#                 "title": "Name",
#                 "type": "string"
#               },
#               "age": {
#                 "title": "Age",
#                 "type": "integer"
#               }
#             },
#             "required": [ "name", "age" ]
#           }
#         }
#       }],
#       tool_choice={
#         "type": "function",
#         "function": {
#           "name": "UserDetail"
#         }
#       }
# )

# # multi-modal models

# chat_handler = Llava15ChatHandler(clip_model_path="path/to/llava/mmproj.bin")
# lm = Llama(
#   model_path="./path/to/llava/llama-model.gguf",
#   chat_handler=chat_handler,
#   n_ctx=2048, # n_ctx should be increased to accommodate the image embedding
# )
# lm.create_chat_completion(
#     messages = [
#         {"role": "system", "content": "You are an assistant who perfectly describes images."},
#         {
#             "role": "user",
#             "content": [
#                 {"type" : "text", "text": "What's in this image?"},
#                 {"type": "image_url", "image_url": {"url": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg" } }
#             ]
#         }
#     ]
# )

# chat_handler = MoondreamChatHandler.from_pretrained(
#   repo_id="vikhyatk/moondream2",
#   filename="*mmproj*",
# )

# lm = Llama.from_pretrained(
#   repo_id="vikhyatk/moondream2",
#   filename="*text-model*",
#   chat_handler=chat_handler,
#   n_ctx=2048, # n_ctx should be increased to accommodate the image embedding
# )

# response = lm.create_chat_completion(
#     messages = [
#         {
#             "role": "user",
#             "content": [
#                 {"type" : "text", "text": "What's in this image?"},
#                 {"type": "image_url", "image_url": {"url": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg" } }

#             ]
#         }
#     ]
# )
# print(response["choices"][0]["text"])


# # use speculative decoding is through the LlamaPromptLookupDecoding class
# llama = Llama(
#     model_path="path/to/model.gguf",
#     draft_model=LlamaPromptLookupDecoding(num_pred_tokens=10) # num_pred_tokens is the number of tokens to predict 10 is the default and generally good for gpu, 2 performs better for cpu-only machines.
# )



# # embeddings

# # To generate text embeddings use create_embedding or embed
# # NOTE: that you must pass embedding=True to the constructor upon model creation for these to work properly


# lm = llama_cpp.Llama(model_path="path/to/model.gguf", embedding=True)

# embeddings = lm.create_embedding("Hello, world!")

# # or create multiple embeddings at once

# embeddings = lm.create_embedding(["Hello, world!", "Goodbye, world!"])
