from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'relatorio' / 'slides_edge_cloud_rl.pptx'
PLOTS = ROOT / 'results' / 'plots'
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
NAVY = RGBColor(15, 23, 42)
BLUE = RGBColor(37, 99, 235)
WHITE = RGBColor(248, 250, 252)
GRAY = RGBColor(71, 85, 105)


def style(slide):
    bg = slide.background.fill
    bg.solid(); bg.fore_color.rgb = WHITE
    shape = slide.shapes.add_shape(1, 0, 0, Inches(0.18), prs.slide_height)
    shape.fill.solid(); shape.fill.fore_color.rgb = BLUE; shape.line.fill.background()


def add_slide(title, bullets=None, image=None, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); style(slide)
    box = slide.shapes.add_textbox(Inches(.65), Inches(.35), Inches(12), Inches(.7))
    p = box.text_frame.paragraphs[0]; p.text = title; p.font.size = Pt(28); p.font.bold = True; p.font.color.rgb = NAVY
    if subtitle:
        sb = slide.shapes.add_textbox(Inches(.7), Inches(1.1), Inches(11.8), Inches(.45))
        sp = sb.text_frame.paragraphs[0]; sp.text = subtitle; sp.font.size = Pt(16); sp.font.color.rgb = GRAY
    if bullets:
        tb = slide.shapes.add_textbox(Inches(.85), Inches(1.45), Inches(5.7 if image else 11.4), Inches(5.5))
        tf = tb.text_frame; tf.word_wrap = True; tf.clear()
        for i, item in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = item; p.font.size = Pt(21); p.font.color.rgb = NAVY; p.space_after = Pt(14)
    if image:
        slide.shapes.add_picture(str(image), Inches(6.5), Inches(1.35), width=Inches(6.35), height=Inches(5.65))
    return slide


slide = add_slide('Escalonamento Edge/Cloud com RL', subtitle='Trabalho 4 · Grupo 3 · Inteligência Artificial')
add_slide('O problema', [
    'Tarefas chegam continuamente com tamanho, prioridade e prazo.',
    'Local: sem custo monetário, mas usa CPU e energia.',
    'Nuvem: preserva recursos, mas adiciona custo e latência.',
    'A decisão atual altera as oportunidades futuras.'
])
add_slide('Por que Aprendizagem por Reforço?', [
    'Não existe rótulo independente para cada decisão.',
    'Objetivos conflitantes: prazo × custo × energia.',
    'Fila e energia criam recompensa atrasada e planejamento.',
    'Chegadas e condições da nuvem são estocásticas.'
])
add_slide('Modelagem do MDP', [
    'Observação: 12 atributos normalizados.',
    'Ações: local, nuvem, adiar ou descartar.',
    'Episódio: até 200 decisões.',
    'Término antecipado quando energia ≤ 5%.',
    'Workloads: uniforme, rajadas e periódico.'
])
add_slide('Função de recompensa', [
    'R = prazo ponderado pela prioridade − custo − energia + penalidades.',
    'Penalidades: descarte, expiração, overflow e esgotamento.',
    'Cada componente é publicado no info para auditoria.',
    'Sucesso operacional é medido separadamente do retorno.'
])
add_slide('Implementação e validação', [
    'Ambiente próprio compatível com Gymnasium.',
    'check_env aprovado.',
    '7 testes: contrato, determinismo, ações, recompensa e render.',
    'Mesma semente + mesmas ações = mesma trajetória.'
])
add_slide('Agentes e baselines', [
    'Agentes: PPO, A2C e DQN.',
    'Baselines: Random, FIFO/Local, Always Cloud e Greedy.',
    'Redes com duas camadas de 128 unidades; γ = 0,99.',
    'Comparação final sob as mesmas sementes de cenário.'
])
add_slide('Protocolo experimental', [
    '5 sementes de treino: 0, 42, 123, 256 e 999.',
    '100.000 timesteps por modelo; 25 treinos.',
    '20 cenários comparativos: 10000–10019.',
    'Holdout final independente: 20000–20019.',
    'Reward shaping avaliado por recompensa canônica comum.'
])
add_slide('Curva média de treinamento', [
    'Recompensa suavizada ao longo dos episódios.',
    'Linha: média entre cinco sementes.',
    'Faixa: intervalo de confiança entre sementes.',
    'Avaliação final permanece separada do treino.'
], PLOTS / 'learning_curves_exp1_algorithms.png')
add_slide('Resultado principal', [
    'DQN: 12,73 ± 0,34 entre sementes.',
    'Melhor baseline: Local, com 11,05.',
    'Ganho do DQN: 15,2%.',
    'DQN: sucesso estrito de 26% na comparação.'
], PLOTS / 'algorithm_comparison.png')
add_slide('Estabilidade entre sementes', [
    'DQN apresentou CV de 2,7%.',
    'PPO: 3,4%; A2C: 3,7%.',
    'No holdout: DQN 11,27 contra FIFO 9,48.'
], PLOTS / 'stability_analysis.png')
add_slide('Reward shaping: o trade-off aparece', [
    'Latência: 71,6% dos prazos; custo 6,58.',
    'Custo: gasto 0,075, mas retorno canônico 10,70.',
    'Balanceado: melhor retorno, custo intermediário.',
], PLOTS / 'reward_shaping_comparison.png')
add_slide('Comportamento aprendido', [
    'DQN balanceado: 86,4% local e 11,9% nuvem.',
    'Foco em latência: uso de nuvem sobe para 39,6%.',
    'Foco em custo: 96,3% local.',
    'Adiar quase nunca foi escolhido: limitação importante.'
], PLOTS / 'action_distribution.png')
add_slide('Sucessos e falhas', [
    '3 sucessos: retorno 18,98–20,77; 70,5%–76,0% dos prazos.',
    '3 falhas: retorno 0,27–1,28; 54,2%–63,6% dos prazos.',
    'Um episódio ruim teve overflow.',
    'A política generaliza, mas não igualmente a todos os workloads.'
])
add_slide('Demonstração com semente surpresa', [
    'Professor informa qualquer semente.',
    'Mesmo cenário para baseline Greedy e DQN.',
    'Mostrar ações, retorno, prazos, perdas, custo e energia.',
    'Comando: python main.py --render [--seed N]'
])
add_slide('Conclusões e limitações', [
    'DQN aprendeu exceções úteis à forte política local.',
    'Reward shaping muda comportamento e não só o retorno.',
    'Limitações: fila agregada, simulador simplificado e política concentrada.',
    'Próximos passos: traces reais, estado da fila e generalização OOD.'
])
prs.save(OUT)
print(OUT)
