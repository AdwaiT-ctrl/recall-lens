"""Send an acknowledged event again and wait for the relay's offset to advance."""

import os
import sys
import time

from kafka import KafkaConsumer, KafkaProducer, TopicPartition

from recall.events import TOPIC
from recall.store import Review

review = Review.model_validate_json(sys.argv[1])
host = os.environ["KAFKA_BOOTSTRAP"]
producer = KafkaProducer(bootstrap_servers=host, acks="all")
try:
    record = producer.send(
        TOPIC, key=review.request_id.bytes, value=review.model_dump_json().encode()
    ).get(timeout=15)
finally:
    producer.close()
partition = TopicPartition(TOPIC, record.partition)
probe = KafkaConsumer(bootstrap_servers=host, group_id="lens-facts-v1", enable_auto_commit=False)
try:
    for _ in range(40):
        offset = probe.committed(partition)
        if offset is not None and offset > record.offset:
            print("Duplicate consumed through offset", offset)
            break
        time.sleep(0.5)
    else:
        raise TimeoutError("Consumer did not acknowledge duplicate")
finally:
    probe.close()
