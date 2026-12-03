# B0 with a pinned base: byte-identical entrypoint to the official example
# (third_party/official_challenge/2627/submissions/team_vllm), only the FROM is digest-pinned.
FROM vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484
COPY entrypoint.sh /opt/submission/entrypoint.sh
RUN chmod +x /opt/submission/entrypoint.sh
ENTRYPOINT ["/opt/submission/entrypoint.sh"]
