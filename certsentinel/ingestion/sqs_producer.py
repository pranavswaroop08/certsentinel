import json, os, boto3
from botocore.exceptions import ClientError

QUEUE_URL  = os.environ.get("SQS_QUEUE_URL", "")
AWS_REGION = os.environ.get("AWS_REGION", "ap-south-1")

class SQSProducer:
    def __init__(self):
        self.client = boto3.client("sqs", region_name=AWS_REGION)
        self.queue  = QUEUE_URL

    def put(self, record: dict) -> bool:
        try:
            self.client.send_message(
                QueueUrl=self.queue,
                MessageBody=json.dumps(record, default=str),
            )
            return True
        except ClientError as e:
            print(f"[SQS] put failed: {e}")
            return False

    def put_batch(self, records: list[dict]) -> int:
        failed = 0
        for i in range(0, len(records), 10):  # SQS max 10/batch
            chunk = records[i:i+10]
            entries = [
                {"Id": str(j), "MessageBody": json.dumps(r, default=str)}
                for j, r in enumerate(chunk)
            ]
            try:
                resp = self.client.send_message_batch(
                    QueueUrl=self.queue,
                    Entries=entries,
                )
                failed += len(resp.get("Failed", []))
            except ClientError as e:
                print(f"[SQS] batch failed: {e}")
                failed += len(chunk)
        return failed