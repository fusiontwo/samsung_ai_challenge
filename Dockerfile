FROM busybox:1.37.0@sha256:a7dbc319b1438115a207e11930dc4bb3e643dcb3ec0bdd694bb36cd8fad289ec

LABEL org.opencontainers.image.source="https://github.com/fusiontwo/samsung_ai_challenge"

WORKDIR /www
RUN printf 'ok\n' > index.html
USER 65534:65534
EXPOSE 8080
CMD ["httpd", "-f", "-p", "8080", "-h", "/www"]
