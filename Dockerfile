FROM vllm/vllm-openai:v0.25.1
RUN pip install --no-cache-dir lm_eval openai
