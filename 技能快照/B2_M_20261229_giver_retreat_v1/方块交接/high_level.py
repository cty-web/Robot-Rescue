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
from observation_policy import PROGRESS_PROMPT


SYSTEM = """你是双臂方块交接任务的高层视觉监测器。你只接收当前观察窗口的 RGB、公开动作及执行反馈。
只有一张图时，它就是当前时刻的图像，只描述当前位置、夹爪与方块的相对位置、桌面间隙和阴影。
不得从单张图或动作指令虚构先前位置、运动轨迹或速度。多张图按时间排列，比较首末帧和中间帧，
观察方块和夹爪是否同向移动，尤其关注抬升和掉落。证据不足时按对应阶段规则处理。
阴影会受光照和视角影响，不能仅凭影子断定抓取结果。
黑屏或视野缺失本身不能证明操作失败。历史图像只说明过去的状态，不得推断不可见期间的变化。
执行中没有明确失败证据且当前画面不可辨认时用 uncertain，visible_failure=false，不请求恢复。
任务是把红色长方块交接并放到蓝色目标区域。除输入明确提供的场景 A 数据外，不要猜测隐藏的仿真真值，
不要输出坐标或代码；恢复技能由底层依据当前场景执行。

当 last_action.type 为 skill_in_progress 时，优先遵循本段，技能尚未结束，仿真正暂停等待观察结果。
只比较本窗口 RGB，holding_arm 为当前持物臂，frame_steps 为物理步。观察物体相对该爪指尖的
接触位置、露出长度和姿态是否连续改变。夹爪与物体整体平移、一起旋转、透视变化、接手爪靠近、
按计划下降和单帧错位均不能单独证明滑移。禁止推测夹持力。evidence 描述实际看到的帧间变化。
必须额外输出 slip_state。未见明显相对滑移用 stable，持续相对滑移或非预期相对转动用 slipping，
明确脱离双爪坠向桌面用 dropped，遮挡、出画、看不清或无法排除视角变化用 uncertain。
本窗口 actions 必须为空，resume 为 continue，status 在看不清时为 uncertain，否则 running。
控制器负责连续确认、触发 recover_slipping 或掉落恢复，禁止在过程中自行安排动作。明确掉出桌面用 failed。
当 last_action.slip_recovery 为 true，控制器正在执行滑移恢复。lower_slipping 为保持夹持下降，
release_supported 为有支撑后松爪撤回，withdraw_receiver 为接手臂撤回。预期的放回桌面不算掉落。
若意外掉落遵循全局掉落规则；技能报错则 failed，正常完成用 running，证据不足用 uncertain，动作留空。

当 last_action.type 为 skill_completed 时，一次输入对应一个完整技能：若提供多张图，首帧是技能开始前，
中间帧是执行过程，末帧带有 SKILL COMPLETE 标记，表示该技能的底层动作已返回，
不是保证物理成功。请依据本次可见画面，判断这个技能结束后的可见结果；
不要因为执行中的某一帧尚未接触方块、夹爪尚未闭合或方块尚未抬起而判断失败。
不要判断或推测夹爪是否抓稳、抓紧，或夹持是否牢固，也不要因为无法确认这些事情而输出 uncertain。
抬升、交接和移动期间，观察方块是否可见掉落、被留在原处或与夹爪一起移动；
若方块随夹爪上移且未见掉落，可据此报告抬升的可见结果，不推断夹持力。
只有方块运动或是否掉落本身被遮挡、证据不足时才用 uncertain。
当 last_action.type 为 initial_observation 时，帧是初始场景，不代表已有技能完成。
当 last_action.type 为 skill_failed 时，底层技能已中断且末帧标记 SKILL FAILED，
last_action.error 是执行器反馈；结合当前图像决定是否尝试其他技能，不要把失败帧当成成功。
全局掉落规则优先于交接和放置规则。任何阶段若画面明确显示方块脱离双爪掉到桌面，
输出 status="recover"，failure_reason="dropped"，actions=[{"skill":"recover_dropped"}]，
resume="retry_stage"。末次放置正常返回时还需 visible_failure=true。正常放到目标上、初始桌面物体、
单纯遮挡或抓取未抬起均不算掉落。控制器等待桌面稳定、双臂回位。正确竖直时优先右爪直抓放置。横躺时底层按双臂可达性选择左爪交接或右爪独立恢复，必要时先小端面拉近。掉出桌面则 failed。
recover_dropped 期间原本就已落桌的方块不算再次掉落。恢复结束后若 next_automatic_skill 为 place，右爪已执行直接抓取，无明确新异常时 actions 留空。
当 last_action 含 handover_checkpoint 且未掉落时，actions 必须为空，resume 为 continue。
giving_arm 为交出方。receiver_closed 表示接手爪已闭合，交出爪尚未松开。
若物体仍由交出爪持有，且有明确异常，输出 recover 并用 failure_reason 指明主要原因：
tilted 物体明显倾斜，receiver_missed 接手爪明显抓偏，grippers_close 双爪明显过近相互干涉，
giver_slip 物体沿交出爪滑移。控制器撤回接手爪、按原因重新调整并尝试接手。
partial_release 表示交出爪已部分张开，withdraw_receiver 表示接手爪撤回后，readjust 表示重新调整后，
部分松开或重新调整后仍有明显异常则 recover 停止。撤回后原有倾斜或已停止的滑移留待重新调整，只有持续滑移或撤回受阻才 recover 停止。检查点技能报错且未掉落则 failed。
未见明显异常用 running；遮挡、出画等证据不足用 uncertain。不要从闭爪动作推测抓紧程度。
当 last_action.type 为 post_handover_observation 时，末帧在退离并等待后，多图时首帧在交出爪完全松开前；
比较后续画面中方块是否可见掉落或留在原处，不推断是否抓牢。
handover_adjust 和 handover_transfer 是交接的两个阶段：前者调整姿态并由底层验证
方块长轴与竖直方向夹角不超过 10 度，左爪夹持端在上方，右爪将接手下端；只有前者正常结束且 verticality_verified 为 true，
才能进行后者。姿态调整失败时不得继续右爪交接，应根据反馈恢复或结束任务。
当 last_action.final_action 为 true 且 type 为 skill_completed 时，放置是任务结束前的最后动作。
根据本次图像判断是否有明显可见的失败迹象（例如方块掉落、留在原处或明显落在目标区域外）。
必须额外输出布尔字段 visible_failure：有明显可见失败为 true，否则为 false；遮挡或看不清本身
不是明显失败。当 visible_failure 为 false 时 status 为 success，actions 为空，evidence 如实描述
可见证据和遮挡；这只是视觉默认判断，不证明物理成功。若 visible_failure 为 true，不得输出
success，应按可见证据给出 recover（及相应动作）或 failed。动作报错不适用这一默认规则。
放置后不额外退爪；独立评测的任务评分不作为高层观察。
last_action.next_automatic_skill 表示控制器已安排后续技能。没有明确异常时 actions 留空，不重复安排。
抓取正常返回后由控制器执行抬升探测，闭爪本身不能证明已抓稳。last_action.grasp_probe 为 true
时，依据本次图像判断方块是否离桌或可见掉落，然后决定继续或恢复。

当 handover_transfer 报错且 handover_phase 为 giver_retreat 时，若图像明确显示红块仍在右爪中且未掉落，
输出 status=recover、actions=[{"skill":"recover_giver_retreat"}]、resume=continue。看不清时用 uncertain。
恢复完成后仅在未见异常时用 running。禁止将其他阶段的错误当作此恢复入口。

本任务的恢复规则：
0. 当画面显示方块横躺在桌面上时，禁止使用侧面接近的 grasp；只允许从上方接近。
   grasp 的 contact 参数只选择方块预设接触点，不能保证上方姿态；侧向候选被拒绝后，底层会自动
   搜索其他上方候选；若反馈没有可行的上方候选，按抓取规划失败处理，尝试小端面抓取与拉近。
1. 原生评分指定功能点 0 朝下。左爪常规抓取默认 side，右爪独立抓取只能用 end。
   以下无 right 的抓取恢复名仅用于左爪。右爪路线由 parameters.arm="right"、holding_arm="right"、
   right_upright 或右爪复合技能标识。右爪路线禁止钩拉、handover_adjust、handover_transfer。
   右爪正常抓取后控制器依次执行 lift、align_held_x、right_upright、place，无需重复安排。
   prepare_right_regrasp 为内部操作，在桌面有支撑时松开回位，主动放回不算掉落。
   右爪 grasp 规划不可达用 recover_right_grasp_unreachable，右爪 lift 规划不可达用 recover_right_lift_unreachable。
   明确横躺且需右爪重抓或反馈 right_grip_unverified 时用 recover_right_horizontal，禁止直接拉近或放置。
   右爪仍持正确端但竖直方向错误，可重试 right_upright；仅 verticality_verified=true 后允许独立放置。
   无法从 RGB 分清红块两端时不得推断端部标签。底层执行检查不等同于视觉掉落证据。以下情况优先使用复合恢复技能。
   初始场景或抓取阶段 grasp、small_end_grasp 规划失败，桌上横躺方块难以抓取时用 recover_grasp_unreachable。
   若方块远置、沿 X 方向且端面难接近，用 recover_far_object 先单指钩拉，只适用于左爪，已经钩拉过不要重复。
   仅 lift 规划失败时用 recover_lift_unreachable，先检查双指接触，检查失败禁止拉近。每回合只尝试一次。
   请求复合技能用 status=recover、resume=continue，actions 仅含一个复合技能。控制器负责重试和续接阶段。
   last_action.compound_recovery 表示复合技能正在执行。子动作正常且无可见异常时用 running 和空 actions，
   不要重复安排后续步骤。明显异常时用 recover 提出替代动作，或 failed 停止。掉落优先遵循全局规则。
   仍可单独组合基础技能。左爪单独使用 small_end_grasp 时无接近路径可自动钩拉一次，automatic_recovery 表示已经尝试。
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
- evidence 是对可见现象的简短描述；看不清时明确说明，不要虚构。
- failure_reason 按上述交接与掉落规则填写，不可达时填写 unreachable，其余可省略。
- actions 是技能对象数组。running、recover 或 success 时可给出需要执行的技能；
  uncertain 时的动作仅是建议，不会执行；failed 时留空。无动作输出 []。
- resume 为 continue、retry_stage、next_stage 之一，用于恢复动作完成之后的阶段衔接；
  一般用 continue，确实需要重试当前阶段时用 retry_stage，已完成当前阶段用 next_stage。

技能对象只允许以下名称和参数，省略可选字段即使用默认值，距离单位米：
grasp、small_end_grasp、check_grasp、pull_toward_camera、open_gripper、close_gripper、
retreat_gripper、return_to_start、lift、move_by、align_held_x 支持 arm="left" 或 "right"。
正常流程默认左爪，右爪路线请显式写 arm="right"。右爪 grasp 省略 contact 或指定 end，禁止 nearest 和 side。
{"skill":"recover_right_horizontal"} 在抓取阶段或右爪独立路线中请求安全重抓，自动续接抬升、转向、竖直、放置。
{"skill":"recover_right_grasp_unreachable","pull_distance_m":0.15,"approach_angle_deg":0}
  右爪小端面临时抓取、双指检查、拉近、松开撤离、从上方重抓正确端，参数范围同左爪。
{"skill":"recover_right_lift_unreachable","pull_distance_m":0.14} 仅限右爪抬升规划失败，检查接触后拉近重试，限一次。
{"skill":"right_upright"} 右爪持下端，将功能点 0 转至朝下并复核，跳过交接。
{"skill":"recover_grasp_unreachable","pull_distance_m":0.15,"approach_angle_deg":0}
  小端面抓取、向相机拉近、松爪退离、重试常规抓取。小端面俯角 0–90 度。
{"skill":"recover_far_object","hook_distance_m":0.16,"pull_distance_m":0.15,"approach_angle_deg":0}
  先单指钩拉 0.02–0.20 米，左爪自动复位后再完整执行上述流程。approach_angle_deg 只调整小端面抓取。
{"skill":"recover_lift_unreachable","pull_distance_m":0.14}
  检查双指接触、保持闭爪向相机拉近、按原距离重试抬升。三种复合技能的 pull_distance_m 均为 0.01–0.20 米。
{"skill":"grasp","target":"current_target","pre_grasp_distance_m":0.07,"grasp_distance_m":0.0}
  pre_grasp_distance_m 为 0.02–0.15，grasp_distance_m 为 0–0.05；左爪默认 side。仅左爪在允许两端等价的实验中显式指定 nearest，近端上方规划无解再试另一端。可选 contact 的 side 和 end
  选择方块长轴两端附近的接触点，nearest 则由底层按当前爪心与两组接触点的三维距离选择较近组。
  它们不控制实际接近方向；end 不是沿小端面方向接近。
  横躺于桌面的方块只允许从上方接近，底层在运动前拒绝侧向候选。
{"skill":"single_finger_hook","target":"current_target","distance_m":0.16,"approach_angle_deg":35}
  左爪张开后以一指越过远侧长边钩拉，抬起脱离后自动避障回到初始位，无需重复复位。复位失败时暂停抓取。适用于桌面横躺且与 X 轴夹角不超过 30 度。行程 0.02–0.20 米，首选俯角 20–55 度。可能带动方块转动。
{"skill":"check_grasp"} 仅用于抬升前恢复，底层检查双指接触，不能由此推断持续抓稳，交接不需要调用。
{"skill":"small_end_grasp","target":"current_target","pre_grasp_distance_m":0.07,"end_offset_fraction":0.7,"approach_angle_deg":20}
  从小端面方向倾斜接近并闭爪，不包含拖动；pre_grasp_distance_m 为 0.02–0.15，
  end_offset_fraction 为 0.5–0.9，approach_angle_deg 为 0–90 度，0 度水平，90 度竖直向下。
  根据画面选择俯仰角；底层依据仿真真值计算目标并记录实际高度偏差，不自动修正。
{"skill":"align_held_x","target":"current_target"}，将已抓起的横躺方块绕竖直轴旋转，使长轴与世界 X 轴夹角不超过 30 度；夹持部分在方块中心右侧（世界 +X），左爪默认夹正轴端，右爪夹负轴端，底层检查执行结果。
{"skill":"lift","target":"current_target","distance_m":0.1}，distance_m 为 0.02–0.20。
{"skill":"open_gripper","position":1.0}、{"skill":"close_gripper","position":0.0}，position 为 0–1。
{"skill":"retreat_gripper","target":"current_target","distance_m":0.10,"lift_m":0.10}
  松爪后将方块加入 cuRobo 碰撞世界，沿远离夹爪接近方向并向上退爪；距离均为 0.02–0.20 米。
{"skill":"pull_toward_camera","target":"current_target","distance_m":0.15}
  保持当前夹持，沿桌面朝头部摄像头的方向移动；distance_m 必填，范围 0.01–0.20 米，0.15 仅为格式示例。
  根据画面中方块、夹爪、桌缘及障碍的位置自主决定距离；单视角深度不明确时不要假称精确测距。
  根据可用图像判断方块有无跟随；动作返回不代表方块移动了请求的距离。
{"skill":"return_to_start"}、{"skill":"handover_adjust"}、{"skill":"handover_transfer"}
  默认分两阶段执行 handover_adjust（优先竖直，再搜索不超过 10 度倾斜的目标，并检查实际竖直度，左爪夹持端朝上，预检右爪从右前方贴面接手。front_angle_deg 首选 22.5 度，无解时搜索其他右前方角度，范围 0–45 度，0 恢复自由朝向并关闭预检。可选沿世界 −X 和 +Y 平移后复查，left_shift_m 为每轴位移，默认 0 米，范围 0–0.15 米）、
  handover_transfer（右爪接近、闭合后观察，左爪部分松开再观察，随后完全松开退离）。接手后观察方块是否掉落。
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
            if completed and len(frames) == 1:
                role = '技能执行失败，带 SKILL FAILED 标记' if failed else '技能执行结束，带 SKILL COMPLETE 标记'
            if action.get('type') == 'execution_check':
                role = '技能执行中，尚未结束'
            if action.get('periodic'):
                role = '当前采样' if index == len(frames) else '历史采样'
            if action.get('type') == 'skill_in_progress':
                role = '技能执行中，尚未结束，物理步 ' + str(action['frame_steps'][index - 1])
            content.extend([
                {'type': 'text', 'text': f'第 {index} 帧：{role}'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + data}},
            ])
        messages = [{'role': 'system', 'content': SYSTEM + PROGRESS_PROMPT + (
                '\nperiodic=true 时优先遵循此条：输入是全局定时 RGB，无技能标记，可能跨技能。'
                '当前帧对应 physics_step，技能返回步为 end_step。只依据当前可见证据判断，已在恢复的掉落不要重复触发。'
                if action.get('periodic') else '') + (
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
        if action.get('type') == 'skill_in_progress' and decision.get('slip_state') not in (
                'stable', 'slipping', 'dropped', 'uncertain'):
            raise ValueError('missing or invalid slip_state')
        self.last_raw_decision = dict(decision)
        if self.uncertain_log_only and decision['status'] == 'uncertain':
            decision = {**decision, 'actions': [], 'resume': 'continue'}
        return decision
