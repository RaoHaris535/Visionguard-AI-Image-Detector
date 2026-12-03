#!/usr/bin/env bash
set -euo pipefail

container_name="visionguard-warmup"
volume_name="visionguard-warmup-data"

run() {
  printf '\n$'
  printf ' %q' "$@"
  printf '\n'
  "$@"
}

run docker pull nginx:alpine
run docker volume create "$volume_name"
run docker run --detach --name "$container_name" \
  --publish 18080:80 \
  --mount type=bind,source=/tmp/visionguard-warmup,target=/usr/share/nginx/html,readonly \
  nginx:alpine
run docker ps --filter "name=$container_name"
run curl --fail http://127.0.0.1:18080
run docker logs "$container_name"
run docker exec "$container_name" sh -c 'id && ls -la /usr/share/nginx/html && cat /usr/share/nginx/html/index.html'
run docker stop "$container_name"
run docker ps --all --filter "name=$container_name"
run docker rm "$container_name"
run docker volume rm "$volume_name"
run docker image inspect nginx:alpine --format 'image={{.RepoTags}} layers={{len .RootFS.Layers}} size={{.Size}}'
run docker image rm nginx:alpine
