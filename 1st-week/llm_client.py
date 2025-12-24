# llm_client.py
import os
import json
import time
import logging
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

@dataclass
class TokenUsage:
    """Token使用统计"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def update(self, usage_data: Dict[str, int]) -> None:
        """更新token统计"""
        self.prompt_tokens += usage_data.get('prompt_tokens', 0)
        self.completion_tokens += usage_data.get('completion_tokens', 0)
        self.total_tokens += usage_data.get('total_tokens', 0)

    def to_dict(self) -> Dict[str, int]:
        """转换为字典"""
        return {
            'prompt_tokens': self.prompt_tokens,
            'completion_tokens': self.completion_tokens,
            'total_tokens': self.total_tokens
        }

class LLMClient:
    """DeepSeek LLM客户端SDK"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.deepseek.com",
        max_retries: int = 3,
        timeout: int = 30,
        backoff_factor: float = 0.5,
        log_level: str = "INFO"
    ):
        """
        初始化LLM客户端
        
        Args:
            api_key: DeepSeek API密钥，默认为环境变量DEEPSEEK_API_KEY
            base_url: API基础URL
            max_retries: 最大重试次数
            timeout: 请求超时时间（秒）
            backoff_factor: 重试退避因子
            log_level: 日志级别
        """
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("API密钥未提供且未找到环境变量DEEPSEEK_API_KEY")
            
        self.base_url = base_url
        self.timeout = timeout
        self.token_usage = TokenUsage()
        
        # 配置日志
        self._setup_logging(log_level)
        self.logger = logging.getLogger(__name__)
        
        # 创建会话并配置重试机制
        self.session = requests.Session()
        self._setup_retry_strategy(max_retries, backoff_factor)
        
        # 设置请求头
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        })
        
        self.logger.info("LLM客户端初始化完成")

    def _setup_logging(self, log_level: str) -> None:
        """配置日志系统"""
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('llm_client.log', encoding='utf-8')
            ]
        )

    def _setup_retry_strategy(self, max_retries: int, backoff_factor: float) -> None:
        """配置重试策略"""
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=backoff_factor,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"]
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def _create_json_prompt(self, user_message: str, json_schema: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        创建强制JSON输出的prompt
        
        Args:
            user_message: 用户消息
            json_schema: 期望的JSON响应格式
            
        Returns:
            消息列表
        """
        system_prompt = """你是一个专业的AI助手，必须严格按照要求返回JSON格式的响应。
        请确保响应是有效的JSON，不要包含任何额外的文本、解释或Markdown格式。"""
        
        if json_schema:
            schema_str = json.dumps(json_schema, ensure_ascii=False, indent=2)
            system_prompt += f"\n\n请按照以下JSON格式返回响应：\n```json\n{schema_str}\n```"
        
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]

    def chat(
        self,
        message: str,
        model: str = "deepseek-chat",
        json_schema: Optional[Dict] = None,
        temperature: float = 0.3,
        max_tokens: Optional[int] = 1000,
        **kwargs
    ) -> Dict[str, Any]:
        """
        发送聊天请求并强制JSON输出
        
        Args:
            message: 用户消息
            model: 使用的模型
            json_schema: 期望的JSON响应结构
            temperature: 温度参数
            max_tokens: 最大token数
            **kwargs: 其他参数
            
        Returns:
            包含响应和元数据的字典
        """
        start_time = time.time()
        
        # 准备请求数据
        messages = self._create_json_prompt(message, json_schema)
        data = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs
        }
        
        # 移除None值
        data = {k: v for k, v in data.items() if v is not None}
        
        self.logger.info(f"发送请求到模型 {model}, 消息长度: {len(message)}")
        self.logger.debug(f"请求数据: {json.dumps(data, ensure_ascii=False)}")
        
        try:
            response = self.session.post(
                f"{self.base_url}/chat/completions",
                json=data,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            response_data = response.json()
            self._update_token_usage(response_data.get('usage', {}))
            
            # 尝试解析JSON响应
            content = response_data['choices'][0]['message']['content']
            json_response = self._parse_json_response(content)
            
            execution_time = time.time() - start_time
            self.logger.info(f"请求成功完成，耗时: {execution_time:.2f}s")
            
            return {
                "success": True,
                "data": json_response,
                "raw_response": content,
                "model": response_data.get('model'),
                "usage": response_data.get('usage', {}),
                "execution_time": execution_time
            }
            
        except requests.exceptions.RequestException as e:
            execution_time = time.time() - start_time
            error_msg = f"请求失败: {str(e)}"
            self.logger.error(f"{error_msg}, 耗时: {execution_time:.2f}s")
            
            return {
                "success": False,
                "error": error_msg,
                "execution_time": execution_time
            }
        
        except json.JSONDecodeError as e:
            execution_time = time.time() - start_time
            error_msg = f"JSON解析失败: {str(e)}"
            self.logger.error(f"{error_msg}, 原始响应: {content}")
            
            return {
                "success": False,
                "error": error_msg,
                "raw_response": content,
                "execution_time": execution_time
            }

    def _parse_json_response(self, content: str) -> Dict[str, Any]:
        """
        解析JSON响应，处理可能的代码块格式
        
        Args:
            content: 原始响应内容
            
        Returns:
            解析后的JSON字典
        """
        # 清理可能的代码块标记
        content = content.strip()
        if content.startswith('```json'):
            content = content[7:]
        if content.startswith('```'):
            content = content[3:]
        if content.endswith('```'):
            content = content[:-3]
        
        return json.loads(content.strip())

    def _update_token_usage(self, usage_data: Dict[str, int]) -> None:
        """更新token使用统计"""
        if usage_data:
            self.token_usage.update(usage_data)
            self.logger.debug(f"Token使用: {usage_data}")

    def get_token_usage(self) -> Dict[str, int]:
        """获取当前token使用统计"""
        return self.token_usage.to_dict()

    def reset_token_usage(self) -> None:
        """重置token使用统计"""
        self.token_usage = TokenUsage()
        self.logger.info("Token使用统计已重置")

    def health_check(self) -> bool:
        """健康检查"""
        try:
            response = self.session.get(
                f"{self.base_url}/models",
                timeout=10
            )
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.session.close()

# 使用示例
if __name__ == "__main__":
    # 基本使用示例
    with LLMClient() as client:
        # 健康检查
        if client.health_check():
            print("服务健康状态: 正常")
        else:
            print("服务健康状态: 异常")
        
        # 定义JSON响应格式
        json_schema = {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "confidence": {"type": "number"},
                "categories": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["answer", "confidence"]
        }
        
        # 发送请求
        result = client.chat(
            message="请分析人工智能的未来发展趋势",
            json_schema=json_schema,
            temperature=0.3
        )
        
        if result["success"]:
            print("请求成功:")
            print(f"响应数据: {json.dumps(result['data'], ensure_ascii=False, indent=2)}")
            print(f"使用token: {result['usage']}")
            print(f"执行时间: {result['execution_time']:.2f}秒")
        else:
            print(f"请求失败: {result['error']}")
        
        # 查看token统计
        print(f"总Token使用: {client.get_token_usage()}")