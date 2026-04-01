import streamlit as st
import requests
import base64
import json
from PIL import Image
import cv2
import numpy as np

# -------------------------- 百度AI API配置（替换为你的真实密钥） --------------------------
BAIDU_API_KEY = st.secrets.get("BAIDU_API_KEY", "5TLNKTpnf1k0sMQZjKA1HC8I")
BAIDU_SECRET_KEY = st.secrets.get("BAIDU_SECRET_KEY", "WSCyYNu9Ghu4mB904wfNCCZ6Hn196j2a")
BAIDU_ACCESS_TOKEN_URL = "https://aip.baidubce.com/oauth/2.0/token"
BAIDU_BODY_ANALYSIS_URL = "https://aip.baidubce.com/rest/2.0/image-classify/v1/body_analysis"

# -------------------------- 获取百度AI访问令牌 --------------------------
@st.cache_data(ttl=86400)
def get_access_token():
    params = {
        "grant_type": "client_credentials",
        "client_id": API_KEY,
        "client_secret": SECRET_KEY
    }
    try:
        response = requests.post(BAIDU_ACCESS_TOKEN_URL, params=params, timeout=10)
        response.raise_for_status()
        return response.json().get("access_token")
    except Exception as e:
        st.error(f"令牌获取失败：{str(e)}")
        return None


# -------------------------- 调用百度AI人体关键点检测 --------------------------
def analyze_body_image(image_bytes):
    access_token = get_access_token()
    if not access_token:
        return None, "API密钥错误，请检查是否填写正确！"

    try:
        base64_image = base64.b64encode(image_bytes).decode("utf-8")
        params = {"access_token": access_token}
        headers = {"Content-Type": "application/json"}
        data = {"image": base64_image}
        response = requests.post(BAIDU_BODY_ANALYSIS_URL, params=params, headers=headers, data=json.dumps(data),
                                 timeout=15)
        response.raise_for_status()
        return response.json(), None
    except Exception as e:
        return None, f"AI分析失败：{str(e)}（请检查照片是否清晰）"


# -------------------------- 体态分析核心算法（高低肩/骨盆/脊柱） --------------------------
def analyze_posture(body_info):
    keypoints = body_info.get("person_info", [{}])[0].get("body_parts", {})
    if not keypoints:
        return None, "未检测到人体！请上传**全身背部清晰照**，身体直立、无遮挡、光线充足"

    # 提取关键部位坐标（百度AI固定索引：10左肩/11右肩/12左髋/13右髋）
    kp = {
        "ls": keypoints.get("10", {"x": 0, "y": 0}),
        "rs": keypoints.get("11", {"x": 0, "y": 0}),
        "lh": keypoints.get("12", {"x": 0, "y": 0}),
        "rh": keypoints.get("13", {"x": 0, "y": 0})
    }

    # 高低肩分析（y轴向下，差值越大越严重）
    s_diff = abs(kp["ls"]["y"] - kp["rs"]["y"])
    s_level = "正常" if s_diff < 10 else "轻度高低肩" if s_diff < 20 else "重度高低肩"

    # 骨盆倾斜分析
    h_diff = abs(kp["lh"]["y"] - kp["rh"]["y"])
    h_level = "正常" if h_diff < 8 else "轻度骨盆倾斜" if h_diff < 15 else "重度骨盆倾斜"

    # 脊柱侧弯分析（肩-髋中心X轴偏移）
    s_center_x = (kp["ls"]["x"] + kp["rs"]["x"]) / 2
    h_center_x = (kp["lh"]["x"] + kp["rh"]["x"]) / 2
    sp_offset = abs(s_center_x - h_center_x)
    sp_level = "正常" if sp_offset < 5 else "轻度脊柱侧弯" if sp_offset < 12 else "重度脊柱侧弯"

    # 汇总结果
    result = {
        "高低肩": {"差值": round(s_diff, 1), "评估": s_level},
        "骨盆倾斜": {"差值": round(h_diff, 1), "评估": h_level},
        "脊柱侧弯": {"偏移量": round(sp_offset, 1), "评估": sp_level}
    }
    return result, None


# -------------------------- 个性化康复建议生成 --------------------------
def get_rehab_suggestions(res):
    suggestions = []
    if res["高低肩"]["评估"] != "正常":
        suggestions.append(
            {"问题": "高低肩", "动作": "靠墙拉伸、单臂划船、泡沫轴放松", "说明": "每天2组×15次，强化薄弱侧，放松紧张侧"})
    if res["骨盆倾斜"]["评估"] != "正常":
        suggestions.append(
            {"问题": "骨盆倾斜", "动作": "臀桥、蚌式开合、骨盆卷动", "说明": "每天3组×12次，强化核心与臀部肌群"})
    if res["脊柱侧弯"]["评估"] != "正常":
        suggestions.append(
            {"问题": "脊柱侧弯", "动作": "猫牛式、侧平板、自由泳划臂", "说明": "每周3-5次，平衡脊柱两侧肌肉张力"})
    if not suggestions:
        suggestions.append({"问题": "体态正常", "动作": "靠墙站立、定时拉伸、端正坐姿", "说明": "坚持习惯，预防体态问题"})
    return suggestions


# -------------------------- 小程序4大页面搭建（自动适配电脑/手机） --------------------------
def main():
    st.set_page_config(page_title="智能体态评估", page_icon="🦴", layout="wide")
    # 初始化页面状态，防止刷新丢失
    if "page" not in st.session_state:
        st.session_state.page = "home"

    # 页面1：首页（引导页）
    if st.session_state.page == "home":
        st.title("🦴 智能体态评估小程序")
        st.subheader("AI一键检测高低肩/骨盆倾斜/脊柱侧弯")
        st.markdown(
            "### 📌 检测要求\n1. 上传**全身背部照**（身体直立、双臂自然下垂）\n2. 光线充足、无遮挡、背景简单\n3. 免费检测，生成个性化康复建议")
        if st.button("开始免费评估 🚀", use_container_width=True, type="primary"):
            st.session_state.page = "upload"
            st.rerun()

    # 页面2：拍照/上传照片页
    elif st.session_state.page == "upload":
        st.title("📸 上传/拍摄背部照片")
        st.warning("⚠️ 照片不符合要求会导致识别失败，请严格按提示拍摄！")
        # 支持本地上传+相机拍摄（手机端自动唤醒相机）
        img_file = st.file_uploader("选择本地照片", type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed") or st.camera_input("现场拍摄照片")

        if img_file is not None:
            st.image(img_file, caption="已选择的照片", use_column_width=True)
            st.session_state.img = img_file.getvalue()  # 保存照片字节
            # 分析按钮
            if st.button("开始AI分析 🔍", use_container_width=True, type="primary"):
                with st.spinner("AI正在分析，约3-5秒..."):
                    body_info, err = analyze_body_image(st.session_state.img)
                    if err:
                        st.error(err)
                    else:
                        st.session_state.body = body_info
                        st.session_state.page = "result"
                        st.rerun()
        # 返回首页按钮
        if st.button("← 返回首页", use_container_width=True):
            st.session_state.page = "home"
            st.rerun()

    # 页面3：AI评估结果页（带关键点标注）
    elif st.session_state.page == "result":
        st.title("📊 AI体态评估结果")
        body_info = st.session_state.body
        res, err = analyze_posture(body_info)
        if err:
            st.error(err)
            st.button("← 重新上传", on_click=lambda: st.session_state.update(page="upload"), use_container_width=True)
            return

        # 三列展示核心结果，直观清晰
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("高低肩", res["高低肩"]["评估"], f"差值：{res['高低肩']['差值']}")
        with c2:
            st.metric("骨盆倾斜", res["骨盆倾斜"]["评估"], f"差值：{res['骨盆倾斜']['差值']}")
        with c3:
            st.metric("脊柱侧弯", res["脊柱侧弯"]["评估"], f"偏移：{res['脊柱侧弯']['偏移量']}")

        # 绘制AI关键点标注图（绿色点为识别部位）
        img = Image.open(st.session_state.img)
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        for k in body_info["person_info"][0]["body_parts"].values():
            cv2.circle(img_cv, (int(k["x"]), int(k["y"])), 6, (0, 255, 0), -1)
        st.image(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB), caption="AI人体关键点标注", use_column_width=True)

        # 按钮组
        b1, b2 = st.columns(2)
        with b1:
            st.button("← 重新检测", on_click=lambda: st.session_state.update(page="upload"), use_container_width=True)
        with b2:
            st.button("查看康复建议 💪", on_click=lambda: st.session_state.update(page="suggest", res=res),
                      use_container_width=True, type="primary")

    # 页面4：个性化康复建议页
    elif st.session_state.page == "suggest":
        st.title("💪 个性化康复改善建议")
        suggestions = get_rehab_suggestions(st.session_state.res)
        # 展开式展示每个方案，简洁明了
        for i, item in enumerate(suggestions, 1):
            with st.expander(f"📋 方案{i}：{item['问题']}", expanded=True):
                st.markdown(f"### 推荐动作\n{item['动作']}\n### 执行说明\n{item['说明']}")
        # 重新评估按钮
        st.button("🔄 重新进行体态评估", on_click=lambda: st.session_state.update(page="home"), use_container_width=True,
                  type="primary")


if __name__ == "__main__":
    main()
