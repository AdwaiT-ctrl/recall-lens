"""At-least-once delivery. The projection tolerates a crash on either side of commit."""

import json
import os

from kafka import KafkaConsumer, KafkaProducer

from .store import Review, db, project

TOPIC = "review.v1"


def flush(producer):
    with db() as con:
        rows = con.execute("""select request_id,body from outbox where sent_at is null
                        order by created_at limit 25 for update skip locked""").fetchall()
        for key, body in rows:
            producer.send(TOPIC, key=key.bytes, value=json.dumps(body).encode()).get(timeout=10)
            con.execute("update outbox set sent_at=now() where request_id=%s", (key,))


def run():
    host = os.environ["KAFKA_BOOTSTRAP"]
    producer = KafkaProducer(bootstrap_servers=host, acks="all", retries=3, max_block_ms=12000)
    producer.partitions_for(TOPIC)
    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=host,
        group_id="lens-facts-v1",
        auto_offset_reset="earliest",
        enable_auto_commit=False,
    )
    try:
        while True:
            flush(producer)
            events = consumer.poll(timeout_ms=750, max_records=50)
            for batch in events.values():
                for event in batch:
                    project(Review.model_validate_json(event.value))
            if events:
                consumer.commit()
    finally:
        consumer.close()
        producer.close()


if __name__ == "__main__":
    run()
