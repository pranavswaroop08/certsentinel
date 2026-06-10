import certstream,time,logging
print("Connecting to CertStream...")

def listen_with_retry(callback, url="wss://certstream.calidog.io/"):
    while True:
        try:
            certstream.listen_for_events(callback, url=url)
        except Exception as e:
            logging.warning(f"CT stream died: {e} — retrying in 10s")
            time.sleep(10)
def print_callback(message, context):
    print("MESSAGE TYPE:", message.get("message_type"))

    if message.get("message_type") == "certificate_update":
        domains = message["data"]["leaf_cert"].get("all_domains", [])
        print("Domains:", domains[:5])

certstream.listen_for_events(
    print_callback,
    url="wss://certstream.calidog.io/"
)