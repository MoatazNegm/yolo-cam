FROM caddy:2.11.4
COPY Caddyfile /etc/caddy/Caddyfile
COPY web/ /srv/
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=5 \
  CMD wget -q -O /dev/null http://127.0.0.1:8080/healthz || exit 1
