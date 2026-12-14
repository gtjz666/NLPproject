# 项目协作说明

- 在仓库根目录使用 Windows 本机 Python。通过 `python -X utf8 -m pip install --user -r requirements.txt` 安装依赖。使用本地向量模型时按同样方式安装 `requirements-local.txt`。
- Web 入口为 `python -m uvicorn web.app:app --host 127.0.0.1 --port 8000`。命令行入口为 `python main.py`。
- 修改软件后运行 `python -m unittest discover -s tests`。改动资料入库或检索时，检查学习助手之间的文件和索引隔离。

## 测试报告

- 在 [测试报告](docs/测试报告.docx) 原文件中更新每轮测试结果，沿用编号标题和黑白版式。
- 记录测试条件、样本数、指标口径、结果与结论。标明实测与待验证项，保留关键错误截图及各科小结。
- 提交软件源码、运行所需资源和这一份测试报告。模型权重、课程原件、批量测试日志、运行数据和 API 密钥保存在本地。
