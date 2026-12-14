"""DeepSeek multi-frame visual monitor for the handover task."""

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model_api import OpenAICompatibleClient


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
handover_adjust 和 handover_transfer 是交接的两个阶段：前者调整姿态并由底层验证
方块长轴与竖直方向夹角不超过 10 度，左爪夹持端在上方，右爪将接手下端；只有前者正常结束且 verticality_verified 为 true，
才能进行后者。姿态调整失败时不得继续右爪交接，应根据反馈恢复或结束任务。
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
0. 当画面显示方块横躺在桌面上时，禁止使用侧面接近的 grasp；只允许从上方接近。
   grasp 的 contact 参数只选择方块预设接触点，不能保证上方姿态；侧向候选被拒绝后，底层会自动
   搜索其他上方候选；若反馈没有可行的上方候选，按抓取规划失败处理，尝试小端面抓取与拉近。
1. 原生评分指定功能点 0 朝下，常规抓取省略 contact，默认 side。抓取规划失败时可按顺序恢复：
   small_end_grasp、pull_toward_camera、retreat_gripper，然后 retry_stage 重试常规抓取。撤离后直接抓取，无需复位。
   桌面方块横向远置、沿 X 方向且端面难接近时，可先 single_finger_hook，再从小端面抓取并拉近。
   左爪小端面无可行接近路径且几何条件允许时，控制器可自动勾拉并重试一次。抬升规划失败时，
   底层可依据双指接触自动闭爪拉近并重试一次。automatic_recovery 表示已尝试过的恢复，不要重复。
   底层明确报错时，给出可执行的恢复序列或 failed。不得跳过失败的前置技能，uncertain 不会授权继续。
   小端面抓取或拉近无可行恢复时报告 failed、actions=[]、failure_reason="unreachable"，说明规划失败。
2. 横躺方块抬升后，控制器会调用 align_held_x。长轴与 X 轴夹角不超过 30 度且左爪夹持端在右侧时原地通过。
   由底层完成角度和夹持端检查，不必根据画面精确估角或重复请求转向。场景 A 才提供
   last_action.block_axis_x_angle_deg 和 block_axis_world。调整失败时不得跳过姿态调整直接交接。
3. 右爪 place 报告规划未找到解时，不要把它解释成抓取失败；尝试带不同 yaw_offset_deg 的 place，
   自动搜索已尝试 45 度的整数倍。可选其他偏航角，例如 120 度，避免重复相同角度。
   调整时保持目标点不变。遵守恢复次数预算，不要承诺一定可达。

只输出一个 JSON 对象，包含字段 status、evidence、actions、resume：
- status 为 running、recover、success、uncertain、failed 之一。running 表示继续执行；
  recover 表示技能结束后的局部问题可尝试恢复；success 表示完成后的可见结果符合技能目标；uncertain 表示无法判断，
  只是建议，底层正常返回时继续原任务，底层报错则停止；failed 专指整个任务已失败，系统会立刻停止。
- evidence 是对多帧可见现象的简短描述；看不清时明确说明，不要虚构。
- failure_reason 在不可达失败时填写 unreachable；其他情况可省略。
- actions 是技能对象数组。running、recover 或 success 时可给出需要执行的技能；
  uncertain 时的动作仅是建议，不会执行；failed 时留空。无动作输出 []。
- resume 为 continue、retry_stage、next_stage 之一，用于恢复动作完成之后的阶段衔接；
  一般用 continue，确实需要重试当前阶段时用 retry_stage，已完成当前阶段用 next_stage。

技能对象只允许以下名称和参数，省略可选字段即使用默认值，距离单位米：
{"skill":"grasp","target":"current_target","pre_grasp_distance_m":0.07,"grasp_distance_m":0.0}
  pre_grasp_distance_m 为 0.02–0.15，grasp_distance_m 为 0–0.05；默认 side。仅在允许两端等价的实验中显式指定 nearest，近端上方规划无解再试另一端。可选 contact 的 side 和 end
  选择方块长轴两端附近的接触点，nearest 则由底层按当前爪心与两组接触点的三维距离选择较近组。
  它们不控制实际接近方向；end 不是沿小端面方向接近。
  横躺于桌面的方块只允许从上方接近，底层在运动前拒绝侧向候选。
{"skill":"single_finger_hook","target":"current_target","distance_m":0.16,"approach_angle_deg":35}
  左爪张开后以一指越过远侧长边勾拉并撤离，适用于桌面横躺且与 X 轴夹角不超过 30 度。行程 0.02–0.20 米，首选俯角 20–55 度。可能带动方块转动。
{"skill":"check_grasp"} 仅用于抬升前恢复，底层检查双指接触，不能由此推断持续抓稳，交接不需要调用。
{"skill":"small_end_grasp","target":"current_target","pre_grasp_distance_m":0.07,"end_offset_fraction":0.7,"approach_angle_deg":20}
  从小端面方向倾斜接近并闭爪，不包含拖动；pre_grasp_distance_m 为 0.02–0.15，
  end_offset_fraction 为 0.5–0.9，approach_angle_deg 为 0–90 度，0 度水平，90 度竖直向下。
  根据画面选择俯仰角；底层依据仿真真值计算目标并记录实际高度偏差，不自动修正。
{"skill":"align_held_x","target":"current_target"}，将已抓起的横躺方块绕竖直轴旋转，使长轴与世界 X 轴夹角不超过 30 度；左爪夹持部分必须在方块中心右侧（世界 +X），底层检查执行结果。
{"skill":"lift","target":"current_target","distance_m":0.1}，distance_m 为 0.02–0.20。
{"skill":"open_gripper","position":1.0}、{"skill":"close_gripper","position":0.0}，position 为 0–1。
{"skill":"retreat_gripper","target":"current_target","distance_m":0.10,"lift_m":0.10}
  松爪后将方块加入 cuRobo 碰撞世界，沿远离夹爪接近方向并向上退爪；距离均为 0.02–0.20 米。
{"skill":"pull_toward_camera","target":"current_target","distance_m":0.15}
  保持当前夹持，沿桌面朝头部摄像头的方向移动；distance_m 必填，范围 0.01–0.20 米，0.15 仅为格式示例。
  根据画面中方块、夹爪、桌缘及障碍的位置自主决定距离；单视角深度不明确时不要假称精确测距。
  根据拉动前后多帧确认方块有无跟随；动作返回不代表方块移动了请求的距离。
{"skill":"return_to_start"}、{"skill":"handover_adjust"}、{"skill":"handover_transfer"}
  默认分两阶段执行 handover_adjust（优先竖直，再搜索不超过 10 度倾斜的目标，并检查实际竖直度，左爪夹持端朝上，预检右爪从右前方贴面接手。front_angle_deg 首选 22.5 度，无解时搜索其他右前方角度，范围 0–45 度，0 恢复自由朝向并关闭预检。可选沿世界 −X 和 +Y 平移后复查，left_shift_m 为每轴位移，默认 0 米，范围 0–0.15 米）、
  handover_transfer（右爪接近、闭合后左爪松开退离）。接手后观察方块是否掉落。
{"skill":"place"} 默认自动搜索八个朝向，检查预放置与下降轨迹。{"skill":"place","yaw_offset_deg":120} 仅尝试指定的世界 Z 轴偏航角，范围 -180–180 度。
{"skill":"move_by","x_m":0.0,"y_m":0.0,"z_m":0.05}，各分量为 -0.2–0.2。
{"skill":"wait","steps":125}，steps 为 1–1000 的整数。
阶段未完成或尚在技能中间步骤时，不要把正常过程误判为任务失败。
"""


class DeepSeekMonitor:
    def __init__(self, api_key=None, model='deepseek-flash', max_tokens=1000, timeout=90,
                 uncertain_log_only=False, client=None):
        self.api_key = api_key or os.environ.get('DEEPSEEK_API_KEY')
        if client is None and not self.api_key:
            raise ValueError('Set DEEPSEEK_API_KEY before running')
        self.client = client or OpenAICompatibleClient(
            'https://api.deepseek.com/chat/completions', model, self.api_key,
            timeout=timeout, max_tokens=max_tokens, json_mode=True,
            extra_body={'temperature': 0, 'thinking': {'type': 'disabled'}})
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
        messages = [{'role': 'system', 'content': SYSTEM + (
                '\n本次测试中 uncertain 仅记录证据，actions 必须为空数组，resume 必须为 continue。'
                if self.uncertain_log_only else '')},
                    {'role': 'user', 'content': content}]
        response, self.last_usage = self.client.complete(messages)
        decision = json.loads(response)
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
