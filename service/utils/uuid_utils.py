import secrets
from datetime import datetime
import uuid

def generate_uuid():
    #used to use:
    # uuid.uuid4()
    # Generate a secure random 128-bit integer and convert to a UUID
    random_int = secrets.randbits(128)
    generated_uuid =  uuid.UUID(int=random_int)
    print("Secure UUID:", generated_uuid)
    generated_uuid = generated_uuid.hex #removes dashes
  
    # Add Unix timestamp
    # unix_timestamp = str(int(datetime.now().timestamp()))

    complete_uuid = generated_uuid #+ unix_timestamp
    return complete_uuid