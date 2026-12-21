"""Interactive Push-T viewer.

Three modes, picked with the buttons in the panel:
    free play  move the mouse to steer the pusher and push the T onto the green goal
    replay     watch a recorded demo exactly as it was recorded: the block from the
               recorded keypoints, the pusher from the recorded state, the cursor from
               the recorded action. No physics runs in replay.
    ai play    a policy looks at the last 2 observations, plans 16 actions, runs the
               first 8, then plans again, for up to MAX_STEPS steps. For now the policy
               is a dummy that plans a random straight path.

Pick an episode with the arrow buttons (or the left/right keys), or type its number
and press enter.

Run from the repo root:
    python scripts/sim.py        # start in free play
    python scripts/sim.py 5      # start replaying episode 5

Keys: space pause, r reset, esc quit, left/right episode, digits + enter jump to episode
"""
import sys

import gymnasium as gym
import gym_pusht  # registers gym_pusht/PushT-v0
import numpy as np
import pygame
import pygame.gfxdraw

from data_utils import col, load_episode, load_table
from normalize import load_stats, normalize, unnormalize

SCALE = 1.5  # size of the whole window


def s(v):
    """Scale a size from base pixels to window pixels."""
    return int(round(v * SCALE))


MARGIN, SIZE, PANEL = s(24), s(512), s(280)
FPS, STEP_EVERY = 60, 6  # draw at 60 fps, step every 6 frames = 10 Hz like the dataset
MAX_STEPS = 300  # ai play: steps per round
N_OBS, N_PLAN, N_RUN = 2, 16, 8  # ai play: observe 2, plan 16, run 8

BG = (17, 19, 24)
ARENA = (26, 29, 36)
GRID = (34, 38, 47)
HOVER = (48, 54, 66)
GOAL = (64, 160, 110)
BLOCK = (226, 232, 240)
PUSHER = (91, 141, 239)
CURSOR = (255, 107, 107)
PATH = (90, 80, 120)
TEXT = (220, 224, 232)
DIM = (120, 128, 142)
GREEN = (111, 207, 151)


def to_screen(p):
    """Env pixels (0-512) to window pixels."""
    return int(p[0] * SCALE) + MARGIN, int(p[1] * SCALE) + MARGIN


def mix(a, b, f):
    return tuple(int(x + (y - x) * f) for x, y in zip(a, b))


def tee(body, shapes):
    """Screen corners of the T's two rectangles at the body's pose."""
    return [[to_screen(body.local_to_world(v)) for v in sh.get_vertices()] for sh in shapes]


def fill_poly(surf, pts, color):
    pygame.gfxdraw.filled_polygon(surf, pts, color)
    pygame.gfxdraw.aapolygon(surf, pts, color)


def fill_circle(surf, center, r, color):
    pygame.gfxdraw.filled_circle(surf, *center, r, color)
    pygame.gfxdraw.aacircle(surf, *center, r, color)


def observe():
    """The current observation as the model sees it: (18,) normalized pusher + keypoints."""
    o = sim.get_obs()
    state = normalize(o["agent_pos"], stats["observation.state"])
    keypoints = normalize(o["environment_state"], stats["observation.environment_state"])
    return np.concatenate([state, keypoints])


def policy(obs):
    """Dummy policy: a straight path from the pusher in a random direction.

    The diffusion policy will replace this, with the same input and output.

    Args:
        obs (np.ndarray): (2, 18) last two observations, normalized

    Returns:
        np.ndarray: (16, 2) planned actions, normalized to [-1, 1]
    """
    heading = rng.normal(size=2)
    heading /= np.linalg.norm(heading)
    steps = np.arange(1, N_PLAN + 1)[:, None] * 0.03 * heading
    return np.clip(obs[-1, :2] + steps, -1, 1)


def reset():
    """Start over in the current mode. Returns step, trail, action, coverage."""
    global seed, obs_hist, plan, plan_i, max_cov
    if mode == "replay":
        return 0, [], demo["action"][0], 0.0
    seed = int(rng.integers(0, 10_000))
    env.reset(seed=seed)
    obs_hist = [observe()] * N_OBS  # repeat the first frame, like the padding in dataset.py
    plan, plan_i, max_cov = None, 0, 0.0
    return 0, [], np.array(sim.agent.position), 0.0


def pick(ep):
    """Switch to replaying episode ep."""
    global mode, episode, demo
    mode, episode = "replay", ep % n_episodes
    demo = load_episode(table, episode)
    return reset()


def next_episode(d):
    if mode != "replay":
        return pick(0 if d > 0 else n_episodes - 1)
    return pick(episode + d)


def play(m):
    """Switch to "free" or "ai" play."""
    global mode
    mode = m
    return reset()


env = gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos")
sim = env.unwrapped
env.reset()  # builds the goal and block shapes, which replay uses for drawing the goal
stats = load_stats()
rng = np.random.default_rng()

table = load_table()
n_episodes = int(col(table, "episode_index").max()) + 1
# wrap around like the arrow buttons, so 206 is episode 0 and -1 is the last one
episode = int(sys.argv[1]) % n_episodes if len(sys.argv) > 1 else 0
mode = "replay" if len(sys.argv) > 1 else "free"
demo = load_episode(table, episode)

pygame.init()
screen = pygame.display.set_mode((MARGIN * 3 + SIZE + PANEL, MARGIN * 2 + SIZE))
pygame.display.set_caption("Push-T")
font = pygame.font.SysFont("menlo", s(15))
title_font = pygame.font.SysFont("menlo", s(24), bold=True)
clock = pygame.time.Clock()

# panel buttons: [<] episode n [>], then free play / ai play
PX = MARGIN * 2 + SIZE
prev_btn = pygame.Rect(PX, MARGIN + s(44), s(32), s(30))
label_box = pygame.Rect(PX + s(38), MARGIN + s(44), s(170), s(30))
next_btn = pygame.Rect(PX + s(214), MARGIN + s(44), s(32), s(30))
free_btn = pygame.Rect(PX, MARGIN + s(80), s(120), s(30))
ai_btn = pygame.Rect(PX + s(126), MARGIN + s(80), s(120), s(30))

step, trail, action, coverage = reset()
frame, paused, running, typed = 0, False, True, ""

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if prev_btn.collidepoint(event.pos):
                step, trail, action, coverage = next_episode(-1)
            elif next_btn.collidepoint(event.pos):
                step, trail, action, coverage = next_episode(1)
            elif free_btn.collidepoint(event.pos):
                step, trail, action, coverage = play("free")
            elif ai_btn.collidepoint(event.pos):
                step, trail, action, coverage = play("ai")
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_r:
                step, trail, action, coverage = reset()
            elif event.key == pygame.K_LEFT:
                step, trail, action, coverage = next_episode(-1)
            elif event.key == pygame.K_RIGHT:
                step, trail, action, coverage = next_episode(1)
            elif event.key == pygame.K_BACKSPACE:
                typed = typed[:-1]
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and typed:
                step, trail, action, coverage = pick(min(int(typed), n_episodes - 1))
                typed = ""
            elif event.unicode.isdigit() and len(typed) < 3:
                typed += event.unicode

    # the mouse is the cursor (the action) in free play
    if mode == "free":
        mx, my = pygame.mouse.get_pos()
        if 0 <= mx - MARGIN < SIZE and 0 <= my - MARGIN < SIZE:
            action = np.array([(mx - MARGIN) / SCALE, (my - MARGIN) / SCALE])

    frame += 1
    last_frame = mode == "replay" and step == len(demo["action"]) - 1
    round_over = mode == "ai" and (step >= MAX_STEPS or coverage > 0.95)
    if not paused and frame % STEP_EVERY == 0:
        if mode == "replay":
            if not last_frame:
                step += 1
                trail = (trail + [tuple(demo["state"][step])])[-40:]
        elif not round_over:
            if mode == "ai":
                # plan 16, run 8, plan again
                if plan is None or plan_i == N_RUN:
                    plan = unnormalize(policy(np.stack(obs_hist)), stats["action"])
                    plan_i = 0
                action = plan[plan_i]
                plan_i += 1
            _, _, _, _, info = env.step(action)
            coverage = info["coverage"]
            max_cov = max(max_cov, coverage)
            obs_hist = (obs_hist + [observe()])[-N_OBS:]
            step += 1
            trail = (trail + [tuple(sim.agent.position)])[-40:]

    # what to draw: the recorded frame in replay, the live sim otherwise
    if mode == "replay":
        k = demo["keypoints"][step].reshape(8, 2)  # corners 0-3 top bar, 4-7 stem
        block = [[to_screen(p) for p in k[:4]], [to_screen(p) for p in k[4:]]]
        pusher = demo["state"][step]
        action = demo["action"][step]
        succeeded = bool(demo["success"][step])
    else:
        block = tee(sim.block, sim.block.shapes)
        pusher = sim.agent.position
        succeeded = coverage > 0.95

    # table
    screen.fill(BG)
    pygame.draw.rect(screen, ARENA, (MARGIN, MARGIN, SIZE, SIZE), border_radius=s(12))
    for g in range(64, 512, 64):
        pygame.draw.line(screen, GRID, (MARGIN + s(g), MARGIN), (MARGIN + s(g), MARGIN + SIZE - 1))
        pygame.draw.line(screen, GRID, (MARGIN, MARGIN + s(g)), (MARGIN + SIZE - 1, MARGIN + s(g)))

    for pts in tee(sim.get_goal_pose_body(sim.goal_pose), sim.block.shapes):
        fill_poly(screen, pts, GOAL)

    if mode == "replay":
        pygame.draw.aalines(screen, PATH, False, [to_screen(a) for a in demo["action"]])

    for i, p in enumerate(trail):
        fill_circle(screen, to_screen(p), s(3), mix(ARENA, PUSHER, 0.6 * (i + 1) / len(trail)))

    layer = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    for pts in block:
        fill_poly(layer, pts, BLOCK)
    layer.set_alpha(200)  # see-through, so the goal shows under the block
    screen.blit(layer, (0, 0))

    # ai plan: the actions still to run are bright, the rest of the 16 are faint
    if mode == "ai" and plan is not None:
        for i in range(plan_i, N_PLAN):
            color = CURSOR if i < N_RUN else mix(ARENA, CURSOR, 0.4)
            fill_circle(screen, to_screen(plan[i]), s(3), color)

    fill_circle(screen, to_screen(pusher), s(15), PUSHER)

    cx, cy = to_screen(action)
    pygame.gfxdraw.aacircle(screen, cx, cy, s(9), CURSOR)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        pygame.draw.line(screen, CURSOR, (cx + dx * s(5), cy + dy * s(5)),
                         (cx + dx * s(14), cy + dy * s(14)), s(2))

    # info panel
    x, y = PX, MARGIN
    screen.blit(title_font.render("Push-T", True, TEXT), (x, y))

    mouse = pygame.mouse.get_pos()
    for btn in (prev_btn, next_btn, free_btn, ai_btn):
        pygame.draw.rect(screen, HOVER if btn.collidepoint(mouse) else GRID, btn, border_radius=s(6))
    mid = prev_btn.centery
    fill_poly(screen, [(prev_btn.centerx + s(4), mid - s(7)), (prev_btn.centerx + s(4), mid + s(7)),
                       (prev_btn.centerx - s(5), mid)], TEXT)
    fill_poly(screen, [(next_btn.centerx - s(4), mid - s(7)), (next_btn.centerx - s(4), mid + s(7)),
                       (next_btn.centerx + s(5), mid)], TEXT)

    pygame.draw.rect(screen, ARENA, label_box, border_radius=s(6))
    if typed:
        label, color = f"go to {typed}_", CURSOR
    elif mode != "replay":
        label, color = "pick an episode", DIM
    else:
        label, color = f"episode {episode} / {n_episodes - 1}", TEXT
    text = font.render(label, True, color)
    screen.blit(text, text.get_rect(center=label_box.center))

    for btn, name, m in ((label_box, None, "replay"), (free_btn, "free play", "free"), (ai_btn, "ai play", "ai")):
        if mode == m:
            pygame.draw.rect(screen, PUSHER, btn, s(2), border_radius=s(6))
        if name:
            text = font.render(name, True, TEXT if mode == m else DIM)
            screen.blit(text, text.get_rect(center=btn.center))

    y = free_btn.bottom + s(26)
    steps = {"free": f"{step}", "replay": f"{step} / {len(demo['action']) - 1}", "ai": f"{step} / {MAX_STEPS}"}[mode]
    screen.blit(font.render("step", True, DIM), (x, y))
    screen.blit(font.render(f"{steps}   ({step / 10:.1f} s)", True, TEXT), (x, y + s(20)))

    y += s(56)
    if mode == "replay":
        result = "reaches 95%" if demo["success"].any() else "never reaches 95%"
        screen.blit(font.render("this demo", True, DIM), (x, y))
        screen.blit(font.render(result, True, GREEN if demo["success"].any() else TEXT), (x, y + s(20)))
        screen.blit(font.render(f"{len(demo['action'])} frames", True, TEXT), (x, y + s(40)))
    else:
        screen.blit(font.render("coverage", True, DIM), (x, y))
        bar = pygame.Rect(x, y + s(24), PANEL - s(20), s(10))
        pygame.draw.rect(screen, ARENA, bar, border_radius=s(5))
        filled = bar.copy()
        filled.width = int(bar.width * min(coverage, 1.0))
        pygame.draw.rect(screen, GREEN if succeeded else PUSHER, filled, border_radius=s(5))
        tick = bar.x + int(bar.width * 0.95)
        pygame.draw.line(screen, TEXT, (tick, bar.y - s(4)), (tick, bar.bottom + s(3)), s(2))
        if mode == "free":
            line = f"{coverage * 100:.1f}%   success at 95%"
        else:
            line = f"{coverage * 100:.1f}%   max {max_cov * 100:.1f}%"
        screen.blit(font.render(line, True, TEXT), (x, y + s(42)))
        if mode == "ai":
            screen.blit(font.render(f"seed {seed}   policy: dummy", True, DIM), (x, y + s(62)))

    y += s(104) if mode == "ai" else s(84)
    a_norm = normalize(action, stats["action"])
    screen.blit(font.render("cursor (action)", True, CURSOR), (x, y))
    screen.blit(font.render(f"px    {action[0]:6.1f}  {action[1]:6.1f}", True, TEXT), (x, y + s(22)))
    screen.blit(font.render(f"norm  {a_norm[0]:+6.3f}  {a_norm[1]:+6.3f}", True, TEXT), (x, y + s(42)))

    y += s(76)
    screen.blit(font.render("pusher", True, PUSHER), (x, y))
    screen.blit(font.render(f"px    {pusher[0]:6.1f}  {pusher[1]:6.1f}", True, TEXT), (x, y + s(22)))

    y += s(64)
    if succeeded:
        screen.blit(title_font.render("success", True, GREEN), (x, y))
    elif paused:
        screen.blit(title_font.render("paused", True, DIM), (x, y))
    elif last_frame:
        screen.blit(title_font.render("end of demo", True, DIM), (x, y))
    elif round_over:
        screen.blit(title_font.render("round over", True, DIM), (x, y))

    screen.blit(font.render("← → episode   type # + enter", True, DIM), (x, MARGIN + SIZE - s(38)))
    screen.blit(font.render("space pause   r reset   esc quit", True, DIM), (x, MARGIN + SIZE - s(16)))

    pygame.display.flip()
    clock.tick(FPS)

pygame.quit()
