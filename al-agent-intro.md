# 对deepseek模型的认识

## 如何通过Python访问deepseek的LLM？

deepseek提供了服务供外部访问其提供的大模型服务，当然这个服务是要收钱的。
DeepSeek API 使用与 OpenAI 兼容的 API 格式，通过修改配置，您可以使用 OpenAI SDK 来访问 DeepSeek API，或使用与 OpenAI API 兼容的软件。

其指导链接在：https://api-docs.deepseek.com/zh-cn/

需要配置2个关键参数，一个是base_url，另外一个是api-key.

api-key需要申请，如果要调用api的模型，除了api-key申请外，账户里面还要有点钱，否则你写好了一个程序，发现没有钱，也是调用不起来的。

## tempreture的设置

在如下的链接里面有建议如何设置deepseek模型的tempreture，如果忘记了，来这儿找一下。
https://api-docs.deepseek.com/zh-cn/quick_start/parameter_settings

其tempreture范围在0-1.5之间，简单来说是什么？温度越低，效果越稳定，越适合用来需要确认性问题的答案，比如数学问题。如果tempreture越高，则越来越随机，越适合用来搞创意的行为。

