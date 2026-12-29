"""Build visual evidence using only public step numbers and RGB images."""


def frame_step(item):
    return item.get('step', item.get('physics_step'))


def wait_samples(start, steps):
    return {start + round(steps*i/3) for i in (1, 2)} - {start, start+steps}


def select_frames(samples, limit=4):
    """Pick the closest available times, retaining both skill boundaries."""
    if limit < 2:
        raise ValueError('need space for both boundaries')
    start, stop = frame_step(samples[0]), frame_step(samples[-1])
    # Zero-step failures still show both boundary labels, never motion evidence.
    if start == stop:
        return [samples[0], samples[-1]]
    by_step = {frame_step(f): f for f in samples if start < frame_step(f) < stop}
    times = sorted(by_step)
    if len(times) > limit-2:
        selected = []
        lo = 0
        for i in range(1,limit-1):
            target = start+(stop-start)*i/(limit-1)
            hi = len(times) - (limit-2-i)
            j = min(range(lo,hi),key=lambda j:abs(times[j]-target))
            selected.append(times[j])
            lo = j+1
        times = selected
    return [samples[0], *[by_step[t] for t in times], samples[-1]]


def render_evidence(folder, selected, skill, returned, marked_path, sheet_path):
    from PIL import Image, ImageDraw
    with Image.open(folder / selected[-1]['path']) as src:
        final = src.convert('RGB')
    w,h = final.size
    status = 'SKILL COMPLETE' if returned else 'SKILL FAILED'
    marked = Image.new('RGB',(w,h+26),'black')
    marked.paste(final,(0,26))
    ImageDraw.Draw(marked).text((4,5), f'{status}  {skill}', fill='white')
    marked.save(marked_path)
    cols = 2 if len(selected)<=4 else 3
    sheet = Image.new('RGB',(cols*w,((len(selected)+cols-1)//cols)*(h+28)),'white')
    draw = ImageDraw.Draw(sheet)
    for i, item in enumerate(selected):
        x,y = (i%cols)*w,(i//cols)*(h+28)
        with Image.open(folder / item['path']) as src:
            sheet.paste(src.convert('RGB'),(x,y+28))
        last = i == len(selected)-1
        draw.rectangle((x,y,x+w-1,y+27),fill='#172b40' if last else '#e5edf5')
        label = status if last else skill+' '+item['kind']
        draw.text((x+5,y+6),f'{i+1}  {label}  step {frame_step(item)}',
                  fill='white' if last else '#172b40')
    sheet.save(sheet_path)
