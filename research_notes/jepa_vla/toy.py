"""A made-up robot for jepa_vla.py: a two-joint arm seen from above, three coloured blocks, "touch the red block". Needs numpy only.

Everything works on batches of N scenes. State: q (N, 2) joint angles, blocks (N, 3, 2) positions; action: change of the joint angles.
"""
import numpy as np

SIZE = 48                      # picture, pixels
LINK = 0.5                     # length of both links
STEP = 0.12                    # largest joint change per control step, rad
DT = 1 / 30                    # seconds per control step
LENGTH = 40                    # control steps per episode
REACH = 0.1                    # the tip touches a block when it is this close
COLORS = ("red", "green", "blue")
RGB = np.array([[220, 50, 40], [40, 190, 70], [50, 90, 230]], np.float32)
PHRASES = ("touch the %s block", "reach for the %s one", "move the arm to the %s block", "%s block")
UNSEEN = "please go to the %s block now"   # never in the training data
ACTION_SPACE, FRAME = "joint_delta/rad", "robot_base"


def joints(q):
    """(N, 2) -> elbow and tip, each (N, 2)"""
    a, b = q[..., 0], q[..., 0] + q[..., 1]
    elbow = LINK * np.stack([np.cos(a), np.sin(a)], -1)
    return elbow, elbow + LINK * np.stack([np.cos(b), np.sin(b)], -1)


def inverse(p):
    """joint angles that put the tip on p (the elbow bends to one side only, so there is one answer)"""
    r2 = (p ** 2).sum(-1)
    bend = np.arccos(np.clip((r2 - 2 * LINK ** 2) / (2 * LINK ** 2), -1, 1))
    return np.stack([np.arctan2(p[..., 1], p[..., 0]) - np.arctan2(np.sin(bend), 1 + np.cos(bend)), bend], -1)


def places(rng, n):
    r, a = rng.uniform(0.4, 0.92, n), rng.uniform(np.radians(15), np.radians(165), n)
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


def scenes(rng, n):
    """start angles and block positions; blocks keep apart"""
    blocks = places(rng, (n, 3))
    while True:
        d = np.linalg.norm(blocks[:, :, None] - blocks[:, None], axis=-1) + 9 * np.eye(3)
        close = d.min((1, 2)) < 0.4
        if not close.any():
            return inverse(places(rng, n)), blocks
        blocks[close] = places(rng, (close.sum(), 3))


def move(q, action):
    return np.clip(q + np.clip(action, -STEP, STEP), [-1.6, 0.0], [3.2, 3.1])


def expert(q, target):
    return np.clip(0.5 * (inverse(target) - q), -STEP, STEP)


def render(q, blocks):
    """(N, SIZE, SIZE, 3) uint8; soft edges, so positions between pixels show"""
    c = (np.arange(SIZE, dtype=np.float32) + 0.5) / SIZE * 2.1
    pix = np.stack(np.meshgrid(c - 1.05, 1.35 - c), -1)
    img = np.full((len(q), SIZE, SIZE, 3), 25, np.float32)

    def paint(dist, radius, color):
        cover = np.clip((radius - dist) * SIZE / 2.1 + 0.5, 0, 1)[..., None]
        img[:] = img * (1 - cover) + cover * color

    def segment(a, b):
        ab, ap = (b - a)[:, None, None], pix[None] - a[:, None, None]
        t = np.clip((ap * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-9), 0, 1)[..., None]
        return np.linalg.norm(ap - t * ab, axis=-1)

    elbow, tip = (x.astype(np.float32) for x in joints(q))
    paint(segment(np.zeros_like(elbow), elbow), 0.05, 150)
    paint(segment(elbow, tip), 0.04, 200)
    for i in range(3):
        paint(np.linalg.norm(pix[None] - blocks[:, None, None, i].astype(np.float32), axis=-1), 0.15, RGB[i])
    paint(np.linalg.norm(pix[None] - tip[:, None, None], axis=-1), 0.045, 255)
    return img.round().astype(np.uint8)


def demos(rng, n, length=30, noise=0.03):
    """n demonstrations of each task, in the format that jepa_vla.py also reads from files. The arm is pushed off its way at
    random and the expert's answer is recorded, so the policy sees how to get back."""
    want = np.repeat(np.arange(3), n)
    q, blocks = scenes(rng, 3 * n)
    target = blocks[np.arange(3 * n), want]
    frames, state, action = [], [], []
    for _ in range(length):
        a = expert(q, target)
        frames.append(render(q, blocks))
        state.append(q)
        action.append(a)
        q = move(q, a + rng.normal(0, noise, a.shape))
    frames, state, action = (np.stack(x, 1) for x in (frames, state, action))
    return [{"frames": frames[i], "q": state[i].astype(np.float32), "action": action[i].astype(np.float32),
             "text": PHRASES[rng.integers(len(PHRASES))] % COLORS[want[i]]} for i in range(3 * n)]


def play(rng, n, length, every=1):
    """videos without a task: smooth random movements. frames (n, length, SIZE, SIZE, 3), of which only
    every `every`-th is drawn and returned; q, action"""
    q, blocks = scenes(rng, n)
    speed = rng.uniform(-STEP, STEP, (n, 2))
    frames, state, action = [], [], []
    for t in range(length):
        speed = np.clip(0.8 * speed + rng.normal(0, 0.05, (n, 2)), -STEP, STEP)
        if t % every == 0:
            frames.append(render(q, blocks))
        state.append(q)
        new = move(q, speed)
        action.append(new - q)
        q = new
    return tuple(np.stack(x, 1) for x in (frames, state, action))
