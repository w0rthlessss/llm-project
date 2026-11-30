"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    # TODO: узлы, рёбра с весами, проверка схемы, разбор встречных замен
    
    graph = nx.DiGraph(conflicts=0)
    
    for res in results:
        for e in res.entities:
            if(e.node_id not in graph):
                graph.add_node(e.node_id, type=e.type, name=e.name, sources=set())
            graph.nodes[e.node_id]["sources"].add(res.chunk_id)
    
    
    for res in results:
        for r in res.relations:
            if(not r.matches_schema()):
                continue
            
            source = r.subject.node_id
            target = r.object.node_id
            if(source not in graph or target not in graph):
                continue
            
            if(not graph.has_edge(source, target)):
                graph.add_edge(source, target, type=r.type, sources=set())
            graph.edges[source, target]["sources"].add(res.chunk_id)
    
    for node in graph.nodes.values():
        node["sources"] = sorted(node["sources"])
    
    for e in graph.edges.values():
        e["weight"] = len(e["sources"])
        e["sources"] = sorted(e["sources"])
    
    for source, target in list(graph.edges):
        if source >= target:
            continue

        forward = graph.edges[source, target]
        backward = graph.get_edge_data(target, source)
        if forward["type"] != "REPLACED_BY" or backward is None or backward["type"] != "REPLACED_BY":
            continue

        graph.graph["conflicts"] += 1
        if forward["weight"] <= backward["weight"]:
            graph.remove_edge(source, target)
        if backward["weight"] <= forward["weight"]:
            graph.remove_edge(target, source)    
    
    return graph
    
    raise NotImplementedError("Реализуйте build_graph")
