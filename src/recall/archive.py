"""Store a verified, content-addressed copy in local S3-compatible storage."""

import json
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from .encoders import INDEX
from .source import digest


def archive():
    client = boto3.client(
        "s3",
        endpoint_url="http://objects:9000",
        region_name="us-east-1",
        aws_access_key_id="review",
        aws_secret_access_key="localdev",
    )
    bucket = "recall-lens"
    try:
        client.create_bucket(Bucket=bucket)
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "BucketAlreadyOwnedByYou":
            raise
    manifest = Path("docs/manifest.json").read_bytes()
    release = json.loads((INDEX / "release.json").read_bytes())["release"]
    files = json.loads(manifest)
    for k, sha in files.items():
        body = (INDEX.parent / k).read_bytes()
        if digest(body) != sha:
            raise ValueError(k)
        key = "objects/" + sha
        client.put_object(Bucket=bucket, Key=key, Body=body)
        with client.get_object(Bucket=bucket, Key=key)["Body"] as stream:
            if digest(stream.read()) != sha:
                raise ValueError(k)
    client.put_object(Bucket=bucket, Key="releases/" + release + ".json", Body=manifest)
    print(release, len(files), "objects verified on MinIO")


if __name__ == "__main__":
    archive()
