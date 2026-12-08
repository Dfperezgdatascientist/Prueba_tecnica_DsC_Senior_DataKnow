"""Diagrama de la arquitectura AWS (Graphviz); el .dot se puede editar o importar en otras herramientas."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

DOT = r'''digraph aws {
 rankdir=TB; newrank=true; nodesep=0.3; ranksep=0.4; splines=true; fontname="Helvetica"; dpi=170;
 node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, width=2.1, height=0.62,
       fillcolor="#eef4fb", color="#2a6fbb"];
 edge [color="#6b7280"];
 subgraph cluster_in { label="1. Ingesta"; src [label="Proveedores / APIs\nde precios y compras"];
   sch [label="EventBridge Scheduler\n+ Lambda"]; raw [label="S3 raw\n(versionado)"]; sf [label="Step Functions"]; }
 subgraph cluster_proc { label="2. Datos y modelo"; dq [label="Fargate: calidad"];
   cur [label="S3 curated\n+ Glue Catalog"]; train [label="Fargate: relación,\nbacktest y proyección"];
   art [label="S3 artefactos\n(versionados)"]; }
 subgraph cluster_ag { label="3. Agente"; api [label="Fargate: FastAPI\n+ agente"]; br [label="Bedrock (Claude)"];
   os [label="OpenSearch Serverless\n(RAG)"]; ddb [label="DynamoDB\n(memoria)"]; }
 subgraph cluster_out { label="4. Exposición"; edge1 [label="CloudFront + WAF\n+ ALB + Cognito"];
   user [label="Usuarios"]; ath [label="Athena + QuickSight"]; }
 ops [label="Transversal: IAM · KMS · Secrets Manager · CloudWatch · SNS · ECR + GitHub Actions",
      fillcolor="#fdf0e6", color="#d9722e"];
 {rank=same; src; sch; raw; sf} {rank=same; dq; cur; train; art} {rank=same; br; api; os; ddb}
 {rank=same; user; edge1; ath}
 src->sch->raw->sf; sf->dq; dq->cur->train->art; art->api; api->br; api->os; api->ddb;
 api->edge1 [dir=back]; edge1->user [dir=back, constraint=false]; cur->ath [style=dashed];
 edge1->ops [style=invis];
}'''


def build_diagram(docs: Path, figures: Path) -> Path:
    docs.mkdir(parents=True, exist_ok=True)
    source = docs / "arquitectura_aws.dot"
    source.write_text(DOT, encoding="utf-8")
    target = figures / "arquitectura_aws.png"
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", str(source), "-o", str(target)], check=True)
    elif not target.exists():
        raise RuntimeError("Instala Graphviz (comando 'dot') para generar el diagrama")
    return target
