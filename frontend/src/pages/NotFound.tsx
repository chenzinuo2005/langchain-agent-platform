import { useNavigate } from "react-router-dom";
import { Button, Result } from "antd";
import GradientText from "../reactbits/TextAnimations/GradientText/GradientText";
import FadeContent from "../reactbits/Animations/FadeContent/FadeContent";

export default function NotFound() {
  const navigate = useNavigate();
  return (
    <FadeContent blur duration={600} threshold={0.05}>
      <GradientText className="page-title-gt" colors={["#a855f7", "#ff9ffc", "#b497cf"]} animationSpeed={6}>
        页面不存在
      </GradientText>
      <Result
        status="404"
        title="404"
        subTitle="你访问的页面不存在或已被移动"
        extra={
          <Button type="primary" onClick={() => navigate("/dashboard")}>
            返回仪表盘
          </Button>
        }
      />
    </FadeContent>
  );
}
