"""Kubernetes files: checked without a cluster (the real run was on kind)."""

import yaml

from mldemo import config


def load(name):
    return yaml.safe_load((config.ROOT / "k8s" / name).read_text())


def test_deployment_is_production_shaped():
    d = load("deployment.yaml")
    assert d["kind"] == "Deployment" and d["spec"]["replicas"] >= 2
    c = d["spec"]["template"]["spec"]["containers"][0]
    assert c["readinessProbe"]["httpGet"]["path"] == "/health"
    assert c["livenessProbe"]["httpGet"]["path"] == "/health"
    assert {"cpu", "memory"} <= set(c["resources"]["limits"])
    assert d["spec"]["template"]["spec"]["securityContext"]["runAsNonRoot"]


def test_service_matches_deployment():
    s, d = load("service.yaml"), load("deployment.yaml")
    assert s["spec"]["selector"] == d["spec"]["selector"]["matchLabels"]
    assert s["spec"]["ports"][0]["targetPort"] == d["spec"]["template"]["spec"]["containers"][0]["ports"][0]["containerPort"]
