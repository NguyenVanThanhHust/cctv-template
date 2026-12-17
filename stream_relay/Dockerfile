FROM bluenviron/mediamtx:1.22.1-ffmpeg

# APK_HTTP=1 uses plain-HTTP Alpine mirrors (for networks that intercept TLS).
ARG APK_HTTP=0
RUN if [ "$APK_HTTP" = "1" ]; then sed -i 's#https://#http://#' /etc/apk/repositories; fi \
 && apk add --no-cache python3 py3-yaml

WORKDIR /app
COPY render_config.py mediamtx.base.yml entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh

EXPOSE 8554/tcp 8000/udp 8001/udp 9997/tcp 9998/tcp
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD wget -qO- http://127.0.0.1:9997/v3/paths/list >/dev/null || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
