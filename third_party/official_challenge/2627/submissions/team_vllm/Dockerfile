FROM vllm/vllm-openai:v0.34.0
COPY entrypoint.sh /opt/submission/entrypoint.sh
RUN chmod +x /opt/submission/entrypoint.sh
ENTRYPOINT ["/opt/submission/entrypoint.sh"]
