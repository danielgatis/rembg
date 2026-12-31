# How to use the remove function

## Load the Image

```python
from PIL import Image
from rembg import new_session, remove

input_path = 'input.png'
output_path = 'output.png'

input = Image.open(input_path)
```

## Removing the background

### Without additional arguments

This defaults to the `bria-rmbg` model.

```python
output = remove(input)
output.save(output_path)
```

### With a specific model

You can use the `new_session` function to create a session with a specific model.

```python
model_name = "isnet-general-use"
session = new_session(model_name)
output = remove(input, session=session)
```

### For processing multiple image files

By default, `remove` initialises a new session every call. This can be a large bottleneck if you're having to process multiple images. Initialise a session and pass it in to the `remove` function for fast multi-image support

```python
model_name = "u2netp"
rembg_session = new_session(model_name)
for img in images:
    output = remove(img, session=rembg_session)
```

### With alpha matting

Alpha matting is a post processing step that can be used to improve the quality of the output.

```python
output = remove(input, alpha_matting=True, alpha_matting_foreground_threshold=270,alpha_matting_background_threshold=20, alpha_matting_erode_size=11)
```

### Only mask

If you only want the mask, you can use the `only_mask` argument.

```python
output = remove(input, only_mask=True)
```

### With post processing

You can use the `post_process_mask` argument to post process the mask to get better results.

```python
output = remove(input, post_process_mask=True)
```

### Replacing the background color

You can use the `bgcolor` argument to replace the background color.

```python
output = remove(input, bgcolor=(255, 255, 255, 255))
```

### Prompting SAM

Pass `sam_prompt` to `remove()` for a single prediction. To try several prompts
on the same image, call `prepare_image()` once and reuse the returned object.
The prepared object's `predict()` returns a list containing one grayscale mask
the size of the prepared image. Omitting `sam_prompt` uses a foreground point at
the center.

Points use `[x, y]` pixel coordinates and label `1` for foreground or `0` for
background. `remove()` applies EXIF orientation automatically. Apply
`ImageOps.exif_transpose()` before `prepare_image()` to use the same coordinates.

```python
from PIL import Image, ImageOps
from rembg import new_session, remove
from rembg.sessions.sam import SamSession

session = new_session("sam")
assert isinstance(session, SamSession)
first_prompt = [{"type": "point", "data": [724, 740], "label": 1}]
second_prompt = first_prompt + [{"type": "point", "data": [450, 700], "label": 0}]

with Image.open("examples/plants-1.jpg") as photo:
    one_shot_mask = remove(
        photo, session=session, only_mask=True, sam_prompt=first_prompt
    )
    prepared = session.prepare_image(ImageOps.exif_transpose(photo))

first_mask = prepared.predict(sam_prompt=first_prompt)[0]
second_mask = prepared.predict(sam_prompt=second_prompt)[0]
```

## Save the image

```python
output.save(output_path)
```
