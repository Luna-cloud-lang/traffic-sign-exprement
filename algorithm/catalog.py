"""GTSDB 原始 ID 按 0..42 保序，模型内部使用短 ASCII 名，展示层查中文。"""
NAMES = """限速20 限速30 限速50 限速60 限速70 限速80 解除限速80 限速100 限速120 禁止超车 货车禁止超车
交叉口优先通行 优先道路 减速让行 停车让行 禁止车辆通行 禁止货车通行 禁止驶入
其他危险 向左急弯 向右急弯 连续弯路 路面不平 路面湿滑 右侧变窄 道路施工 注意信号灯 注意行人 注意儿童 注意自行车 路面结冰 注意野生动物
解除所有限制 右转 左转 直行 直行或右转 直行或左转 靠右行驶 靠左行驶 环岛行驶 解除禁止超车 解除货车禁止超车""".split()
CODES = [f"gtsdb_{i:02}" for i in range(len(NAMES))]
ZH = dict(zip(CODES, NAMES))


def cn(code):
    return ZH.get(code, code)


def catalog():
    def group(i):
        if 18 <= i <= 31 or i == 11:
            return "警告"
        if 33 <= i <= 40:
            return "指示"
        if i in (12, 13, 14):
            return "优先权"
        if i in (6, 32, 41, 42):
            return "解除限制"
        return "禁令"
    return [dict(id=i, code=CODES[i], name=name, group=group(i)) for i, name in enumerate(NAMES)]
