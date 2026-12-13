#!/usr/bin/env python
"""Standalone RAG evaluation - bypasses uuid_utils issue."""

import sys
import asyncio
import uuid as std_uuid
from unittest.mock import MagicMock

# Patch uuid_utils before any langchain imports
import uuid_utils
uuid_utils.uuid7 = lambda: std_uuid.uuid4()
uuid_utils.uuid7_int = lambda: int(std_uuid.uuid4().int)
sys.modules['uuid_utils.compat'] = MagicMock(uuid7=lambda: std_uuid.uuid4())

# Now import the rest
from app.config import Settings
from app.container import Container
from app.services.evaluation import EvaluationService

async def run_evaluation():
    """Run the benchmark evaluation."""
    print("Creating test settings...")
    settings = Settings(
        environment="test",
        database_url=None,
        auth_mode="none",
        seed_default_documents=True,
        rate_limit_enabled=False,
        metrics_enabled=False,
        enable_docs=True,
        llm_provider="none",
        embedding_provider="deterministic",
        background_enrichment=False,
        entity_extraction_mode="heuristic",
    )
    
    print("Building container...")
    container = await Container.create(settings)
    await container.startup()
    
    try:
        print("Running evaluation...")
        eval_service = EvaluationService(
            repository=container.repository,
            workflow=container.workflow,
            settings=settings,
        )
        
        report = await eval_service.run("default")
        
        print("\n" + "="*60)
        print("BENCHMARK RESULTS")
        print("="*60)
        print(f"Run ID: {report.run_id}")
        print(f"Total Tests: {report.total_tests}")
        print(f"Passed: {report.passed_count}")
        print(f"Recall@k: {report.overall_recall_at_k:.2f}%")
        print(f"Avg Faithfulness: {report.average_faithfulness:.2f}%")
        print(f"Hallucination Rate: {report.hallucination_rate:.2f}%")
        print(f"Abstention Accuracy: {report.abstention_accuracy:.2f}%")
        print(f"Avg Latency: {report.average_latency_ms}ms")
        print("-"*60)
        
        for result in report.results:
            status = "✅ PASS" if result.passed else "❌ FAIL"
            print(f"\n{result.test_case_id}: {status}")
            print(f"  Question: {result.question}")
            print(f"  Doc: {result.document_title}")
            print(f"  Negative Test: {result.is_negative_test}")
            print(f"  Recall Hit: {result.recall_hit}")
            print(f"  Faithfulness: {result.faithfulness_score:.2f}%")
            print(f"  Hallucination: {result.hallucination_detected}")
            print(f"  Abstention Correct: {result.abstention_correct}")
            print(f"  Latency: {result.latency_ms}ms")
            print(f"  Answer: {result.generated_answer[:150]}...")
        
        return report
        
    finally:
        await container.shutdown()

if __name__ == "__main__":
    report = asyncio.run(run_evaluation())