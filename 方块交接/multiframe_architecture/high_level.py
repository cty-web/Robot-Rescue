"""DeepSeek multi-frame visual monitor for the handover task."""

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


SYSTEM = """你是双臂方块交接任务的高层视觉监测器。你只接收按时间先后排列的 RGB 帧、
公开阶段/动作和历史。图像来自同一个相机；请逐帧比较方块和夹爪在画面中的位置、
相对位置、方块与桌面的间隙，以及方块阴影的位置和变化。尤其观察抬升前后红色方块
在画面中是向上、向下还是未动，并比较夹爪是否同方向移动；观察方块与桌面上阴影的
相对距离是否变化。请在 evidence 中具体写出首帧和末帧的这些可见变化，再作判断；
如果方块和夹爪在画面中一起上移，不要描述成方块未移动。阴影会受光照和视角影响，
应结合方块运动、夹爪运动和桌面间隙判断，不能仅凭影子断定抓取结果。
任务是把红色长方块交接并放到蓝色目标区域。除输入明确提供的场景 A 数据外，不要猜测隐藏的仿真真值，
不要输出坐标或代码；恢复技能由底层依据当前场景执行。

当 last_action.type 为 skill_completed 时，一次输入对应一个完整技能：首帧是技能开始前，
中间帧是执行过程，末帧带有 SKILL COMPLETE 标记，表示该技能的底层动作已返回，
不是保证物理成功。请结合标记前的连续变化和标记帧，判断这个技能结束后的可见结果；
不要因为执行中的某一帧尚未接触方块、夹爪尚未闭合或方块尚未抬起而判断失败。
不要判断或推测夹爪是否抓稳、抓紧，或夹持是否牢固，也不要因为无法确认这些事情而输出 uncertain。
抬升、交接和移动期间，观察方块是否可见掉落、被留在原处或与夹爪一起移动；
若方块随夹爪上移且未见掉落，可据此报告抬升的可见结果，不推断夹持力。
只有方块运动或是否掉落本身被遮挡、证据不足时才用 uncertain。
当 last_action.type 为 initial_observation 时，帧是初始场景，不代表已有技能完成。
当 last_action.type 为 skill_failed 时，底层技能已中断且末帧标记 SKILL FAILED，
last_action.error 是执行器反馈；结合当前图像决定是否尝试其他技能，不要把失败帧当成成功。
当 last_action.type 为 post_handover_observation 时，交接后已等待一段时间；
比较后续画面中方块是否可见掉落或留在原处，不推断是否抓牢。
当 last_action.final_action 为 true 且 type 为 skill_completed 时，放置是任务结束前的最后动作。
根据多帧判断是否有明显可见的失败迹象（例如方块掉落、留在原处或明显落在目标区域外）。
必须额外输出布尔字段 visible_failure：有明显可见失败为 true，否则为 false；遮挡或看不清本身
不是明显失败。当 visible_failure 为 false 时 status 为 success，actions 为空，evidence 如实描述
可见证据和遮挡；这只是视觉默认判断，不证明物理成功。若 visible_failure 为 true，不得输出
success，应按可见证据给出 recover（及相应动作）或 failed。动作报错不适用这一默认规则。
放置后不额外退爪；独立评测的任务评分不作为高层观察。
抓取正常返回后不会立即检查，控制器先执行抬升探测；last_action.grasp_probe 为 true
时，根据抬升前后连续图像判断方块是否随夹爪抬起或可见掉落，然后决定继续或恢复。

本任务的恢复规则：
1. grasp 因规划失败无法找到当前候选可达路径时，输出 recover，按顺序尝试
   small_end_grasp（根据画面选择 approach_angle_deg）、pull_toward_camera（distance_m=0.10）、
   retreat_gripper、return_to_start，然后用 retry_stage 重试原有 grasp。小端面抓取或随后的拉近
   若返回失败，则立即输出 failed、actions=[]，failure_reason="unreachable"，evidence 中说明底层失败；
   恢复序列的中间技能正常完成时不另起恢复，输出 running、actions=[]、resume=continue；回原位后
   输出 retry_stage。不再反复尝试，也不要把规划未找到解描述为已经证明物理上绝对不可达。
2. 左爪抬起横躺方块后，在继续 handover 前检查方块长轴与世界 X 轴的夹角（轴正反等价，
   取 0–90 度）。大于 30 度时输出 recover，调用 align_held_x，完成后继续 handover；
   不大于 30 度则不转。转向恢复使用 resume=continue，不要跳过 handover。
   场景 A 中 last_action.block_axis_x_angle_deg 和 block_axis_world 是
   允许使用的仿真真值；如果这些字段不存在，只能根据画面判断，不能假装知道精确夹角。
3. 右爪 place 报告规划未找到解时，不要把它解释成抓取失败；尝试带不同 yaw_offset_deg 的 place，
   参数是最终放置姿态绕世界竖直轴的角度偏移，例如 120 度；失败后根据历史避免重复相同角度。
   调整时保持目标点不变。遵守恢复次数预算，不要承诺一定可达。

只输出一个 JSON 对象，包含字段 status、evidence、actions、resume：
- status 为 running、recover、success、uncertain、failed 之一。running 表示继续执行；
  recover 表示技能结束后的局部问题可尝试恢复；success 表示完成后的可见结果符合技能目标；uncertain 表示无法判断，
  只是建议，系统将继续原任务；failed 专指整个任务已失败，系统会立刻停止。
- evidence 是对多帧可见现象的简短描述；看不清时明确说明，不要虚构。
- failure_reason 在不可达失败时填写 unreachable；其他情况可省略。
- actions 是技能对象数组。running、recover 或 success 时可给出需要执行的技能；
  uncertain 时的动作仅是建议，不会执行；failed 时留空。无动作输出 []。
- resume 为 continue、retry_stage、next_stage 之一，用于恢复动作完成之后的阶段衔接；
  一般用 continue，确实需要重试当前阶段时用 retry_stage，已完成当前阶段用 next_stage。

技能对象只允许以下名称和参数，省略可选字段即使用默认值，距离单位米：
{"skill":"grasp","target":"current_target","pre_grasp_distance_m":0.07,"grasp_distance_m":0.0,"contact":"side"}
  pre_grasp_distance_m 为 0.02–0.15，grasp_distance_m 为 0–0.05；contact 的 side 和 end
  选择方块长轴两端附近的侧向接触点，end 不是沿小端面方向接近。
{"skill":"small_end_grasp","target":"current_target","pre_grasp_distance_m":0.07,"end_offset_fraction":0.7,"approach_angle_deg":20}
  从小端面方向倾斜接近并闭爪，不包含拖动；pre_grasp_distance_m 为 0.02–0.15，
  end_offset_fraction 为 0.5–0.9，approach_angle_deg 为 0–90 度，0 度水平，90 度竖直向下。
  根据画面选择俯仰角；底层依据仿真真值计算目标并记录实际高度偏差，不自动修正。
{"skill":"align_held_x","target":"current_target"}，将已抓起的横躺方块绕竖直轴旋转，使长轴与世界 X 轴平行。
{"skill":"lift","target":"current_target","distance_m":0.1}，distance_m 为 0.02–0.20。
{"skill":"open_gripper","position":1.0}、{"skill":"close_gripper","position":0.0}，position 为 0–1。
{"skill":"retreat_gripper","target":"current_target","distance_m":0.10,"lift_m":0.10}
  松爪后将方块加入 cuRobo 碰撞世界，沿远离夹爪接近方向并向上退爪；距离均为 0.02–0.20 米。
{"skill":"pull_toward_camera","target":"current_target","distance_m":0.10}
  保持当前夹持，沿桌面朝头部摄像头的方向移动，distance_m 为 0.01–0.20 米。
{"skill":"return_to_start"}、{"skill":"handover"}
{"skill":"place","yaw_offset_deg":120}，放置朝向绕世界竖直轴旋转，范围 -180–180 度，默认 0。
{"skill":"move_by","x_m":0.0,"y_m":0.0,"z_m":0.05}，各分量为 -0.2–0.2。
{"skill":"wait","steps":125}，steps 为 1–1000 的整数。
阶段未完成或尚在技能中间步骤时，不要把正常过程误判为任务失败。
"""


class DeepSeekMonitor:
    def __init__(self, api_key=None, model='deepseek-flash', max_tokens=1000, timeout=90,
                 uncertain_log_only=False):
        self.api_key = api_key or os.environ.get('DEEPSEEK_API_KEY')
        if not self.api_key:
            raise ValueError('Set DEEPSEEK_API_KEY before running')
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.last_usage = {}
        self.uncertain_log_only = uncertain_log_only
        self.last_raw_decision = None

    def decide(self, frames, stage, action, history):
        content = [{'type': 'text', 'text': json.dumps({
            'stage': stage, 'last_action': action,
            'history': history[-20:], 'frame_order': 'oldest_to_newest',
        }, ensure_ascii=False)}]
        completed = isinstance(action, dict) and action.get('type') in (
            'skill_completed', 'skill_failed', 'post_handover_observation')
        failed = completed and action['type'] == 'skill_failed'
        for index, path in enumerate(frames, 1):
            data = base64.b64encode(Path(path).read_bytes()).decode('ascii')
            role = ('技能开始前' if index == 1 else ('技能执行失败，带 SKILL FAILED 标记' if failed else '技能执行结束，带 SKILL COMPLETE 标记')
                    if index == len(frames) else '技能执行中') if completed else '初始场景'
            content.extend([
                {'type': 'text', 'text': f'第 {index} 帧：{role}'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + data}},
            ])
        body = {
            'model': self.model, 'temperature': 0,
            'thinking': {'type': 'disabled'}, 'max_tokens': self.max_tokens,
            'response_format': {'type': 'json_object'},
            'messages': [{'role': 'system', 'content': SYSTEM + (
                '\n本次测试中 uncertain 仅记录证据，actions 必须为空数组，resume 必须为 continue。'
                if self.uncertain_log_only else '')},
                         {'role': 'user', 'content': content}],
        }
        request = urllib.request.Request(
            'https://api.deepseek.com/chat/completions',
            data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
            headers={'Content-Type': 'application/json',
                     'Authorization': 'Bearer ' + self.api_key},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'DeepSeek API HTTP {exc.code}') from None
        self.last_usage = result.get('usage', {})
        decision = json.loads(result['choices'][0]['message']['content'])
        if decision.get('status') not in {'running', 'recover', 'success', 'uncertain', 'failed'}:
            raise ValueError('Invalid DeepSeek status')
        if not isinstance(decision.get('evidence'), str) or not isinstance(decision.get('actions'), list):
            raise ValueError('Invalid DeepSeek decision')
        if decision.get('resume') not in {'continue', 'retry_stage', 'next_stage'}:
            raise ValueError('Invalid DeepSeek resume')
        self.last_raw_decision = dict(decision)
        if self.uncertain_log_only and decision['status'] == 'uncertain':
            decision = {**decision, 'actions': [], 'resume': 'continue'}
        return decision
