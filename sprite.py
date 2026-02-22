import os
import inspect
from sprites import SpritesClient
from sprites.exceptions import ExitError
from sprites.exec import run
import summarizer

# Create a client
client = SpritesClient(token=os.environ["SPRITE_API_TOKEN"])

# Create a sprite
sprite = client.sprite("my-sprite")

fs = sprite.filesystem("/home/sprite")
source = inspect.getsource(summarizer)
print(source)
hello_path = fs / "hello.py"
hello_path.write_text(source)

try:
    process = run(sprite, "python", "hello.py", capture_output=True, check=True)
    print(process.stdout.decode())
except ExitError as e:
    print('exit code:', e.exit_code())
    print('error:', e.stderr.decode())

# delete the sprite
sprite.delete()