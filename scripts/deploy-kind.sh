#!/usr/bin/env bash
# Deploy the API to a local kind cluster with a rolling update.
#
#   bash scripts/deploy-kind.sh            # on the laptop (Git Bash) or in CI
#
# Builds the image with a new tag, loads it into kind and applies the
# manifests with that tag. Kubernetes then replaces the pods one at a time
# (maxUnavailable: 0), so the old version keeps serving until the new pods
# pass their readiness probe. Undo with:
#   kubectl --context kind-ml-demos rollout undo deployment/ml-demos
set -euo pipefail

CLUSTER="${CLUSTER:-ml-demos}"
CTX="kind-$CLUSTER"
TAG="$(git rev-parse --short HEAD)-$(date +%s)"
IMAGE="ml-demos:$TAG"

kind get clusters 2>/dev/null | grep -qx "$CLUSTER" || kind create cluster --name "$CLUSTER" --wait 120s
docker build -q -t "$IMAGE" .
kind load docker-image "$IMAGE" --name "$CLUSTER"

# Same manifests, new image tag: a changed tag is what starts the rollout.
sed "s|image: ml-demos:local|image: $IMAGE|" k8s/deployment.yaml | kubectl --context "$CTX" apply -f -
kubectl --context "$CTX" apply -f k8s/service.yaml
kubectl --context "$CTX" rollout status deployment/ml-demos --timeout=180s
kubectl --context "$CTX" rollout history deployment/ml-demos | tail -n 4

# Smoke test through the Service.
kubectl --context "$CTX" port-forward service/ml-demos 8080:80 >/dev/null 2>&1 &
PF=$!
trap 'kill $PF 2>/dev/null || true' EXIT
for _ in $(seq 1 20); do curl -sf http://127.0.0.1:8080/health >/dev/null && break; sleep 1; done
curl -sf http://127.0.0.1:8080/health
echo
echo "deployed $IMAGE"
