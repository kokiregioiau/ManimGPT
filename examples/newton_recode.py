"""Developer-authored example with two intentional compatibility errors."""

import matplotlib.pyplot as plt
from fractions import Fraction
from manim import *


class NewtonTangents(Scene):
    def construct(self):
        self.camera.background_color = "#0E1727"
        ink, soft, curve_color, tangent_color = "#F0F6FF", "#A5B6D0", "#58AFFF", "#FFC477"
        title = Text("Newton's method", font_size=48, color=ink).to_edge(UP, buff=0.34)
        subtitle = Tex("Tangents solve $x^2 - 2 = 0$", font_size=32, color=soft).next_to(title, DOWN, buff=0.15)
        axes = Axes(x_range=[0.8, 2.4, 0.4], y_range=[-1.4, 2.7, 1], x_length=6.3, y_length=3.85,
                    tips=False, axis_config={"color": soft, "stroke_opacity": 0.65})
        axes.move_to(LEFT * 2.8 + DOWN * 0.55)
        graph = axes.plot(lambda x: x**2 - 2, x_range=[0.85, 2.15, 0.02], color=curve_color)
        curve_name = MathTex("y=x^2-2", font_size=32, color=curve_color).move_to(axes.c2p(1.05, 1.9))

        panel = RoundedRectangle(corner_radius=0.23, width=4.6, height=3.85,
                                 stroke_color="#435472", fill_color="#192741", fill_opacity=1)
        panel.move_to(RIGHT * 3.6 + DOWN * 0.55)
        panel_title = Text("Tangent intercepts", font_size=28, color=ink).move_to(panel.get_top() + DOWN * 0.5)
        rule = MathTex(r"x_{n+1}=x_n-\frac{f(x_n)}{f'(x_n)}", font_size=29, color=soft)
        rule.next_to(panel_title, DOWN, buff=0.18)
        divider = Line(panel.get_left() + RIGHT * 0.35, panel.get_right() + LEFT * 0.35,
                       stroke_color="#435472").next_to(rule, DOWN, buff=0.14)
        initial = MathTex("x_0=2.000000", font_size=32, color=ink).next_to(divider, DOWN, buff=0.2)
        marker = Dot(axes.c2p(2, 2), color=tangent_color, radius=0.085)
        labels = VGroup(initial)
        x = Fraction(2)
        self.play(Write(title), FadeIn(subtitle))
        self.play(Create(axes), Create(graph), FadeIn(curve_name), FadeIn(panel),
                  FadeIn(panel_title), FadeIn(rule), Create(divider), FadeIn(initial))
        self.play(FadeIn(marker))
        for index in range(1, 4):
            self.play(marker.move_to(axes.c2p(float(x), float(x*x - 2))))
            y = x*x - 2
            slope = 2*x
            next_x = x - y/slope
            assert next_x == (x + 2/x)/2
            left, right = float(next_x) - 0.09, float(x) + 0.085
            tangent = Line(axes.c2p(left, float(y) + float(slope)*(left-float(x))),
                           axes.c2p(right, float(y) + float(slope)*(right-float(x))),
                           color=tangent_color)
            intercept = Dot(axes.c2p(float(next_x), 0), radius=0.08, color="#61E9CB")
            step = MathTex(rf"x_{{{index}}}={float(next_x):.6f}", font_size=32, color="#61E9CB" if index == 3 else ink)
            step.next_to(labels[-1], DOWN, buff=0.18)
            self.play(Create(tangent), run_time=0.78)
            self.play(FadeIn(intercept), Write(step), run_time=0.75)
            self.wait(0.4)
            self.play(FadeOut(tangent), FadeOut(intercept), run_time=0.45)
            labels.add(step)
            x = next_x

        assert x == Fraction(577, 408)
        result = Tex(r"Three tangent steps: $x_3=\frac{577}{408}\approx\sqrt{2}$",
                     font_size=34, color="#61E9CB").to_edge(DOWN, buff=0.38)
        self.play(FadeIn(result, shift=UP * 0.12))
        self.wait(1.6)
