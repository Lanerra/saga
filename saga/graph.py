"""An exclusive Neo4j story graph. Only reviewed, sealed chapters enter the graph."""

from neo4j import AsyncDriver, AsyncManagedTransaction
from neo4j.exceptions import ConstraintError

from .story import Project, Publication, Reference

_KEYS = {
    "saga_graph_owner_unique": ("SagaGraphOwner", ("key",)),
    "saga_entity_name": ("Entity", ("name",)),
    "saga_chapter_number": ("Chapter", ("number",)),
    "saga_scene_number": ("Scene", ("chapter", "number")),
}
_IDENTIFIERS = dict(_KEYS.values())
type _Inventory = dict[tuple[object, ...], dict[str, object]]


def _matches(expected: dict[str, object] | None, actual: dict[str, object]) -> bool:
    # Python considers True, 1 and 1.0 equal. Graph identity fields require their exact types.
    if expected != actual:
        return False
    for key, value in actual.items():
        if type(value) is not type(expected[key]):
            return False
        if isinstance(value, list) and any(type(item) is not float for item in value):
            return False
    return True


async def _empty(transaction: AsyncManagedTransaction) -> bool:
    result = await transaction.run("MATCH (n) RETURN 1 LIMIT 1")
    return await result.single() is None


async def _check_schema(transaction: AsyncManagedTransaction, *, fresh: bool = False) -> None:
    constraints = await transaction.run("""
        SHOW CONSTRAINTS YIELD name, type, entityType, labelsOrTypes, properties, ownedIndex
        RETURN name, labelsOrTypes, properties,
               type = 'UNIQUENESS' AND entityType = 'NODE' AND ownedIndex = name AS ready
    """)
    indexes = await transaction.run("""
        SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, owningConstraint, state
        WHERE type <> 'LOOKUP'
        RETURN name, labelsOrTypes, properties,
               type = 'RANGE' AND entityType = 'NODE' AND owningConstraint = name
               AND state = 'ONLINE' AS ready
    """)
    for result in (constraints, indexes):
        seen = set()
        async for row in result:
            name = row["name"]
            if name not in _KEYS or row["ready"] is not True:
                raise ValueError("Unexpected or inactive Neo4j schema. Use a dedicated database.")
            label, properties = _KEYS[name]
            if row["labelsOrTypes"] != [label] or row["properties"] != list(properties):
                raise ValueError("Neo4j identity constraint conflicts with this project.")
            seen.add(name)
        if not fresh and seen != _KEYS.keys():
            raise ValueError("Required Neo4j constraints or backing indexes are missing.")


async def _prepare(transaction: AsyncManagedTransaction) -> None:
    # Schema and data changes must run in separate Neo4j transactions.
    if not await _empty(transaction):
        return
    await _check_schema(transaction, fresh=True)
    for name, (label, properties) in _KEYS.items():
        fields = ", ".join(f"n.{field}" for field in properties)
        await transaction.run(
            f"CREATE CONSTRAINT {name} IF NOT EXISTS FOR (n:{label}) REQUIRE ({fields}) IS UNIQUE"
        )


async def require_empty_graph(driver: AsyncDriver, database: str) -> None:
    """Check the proposed destination before making a new book's settings permanent."""
    async with driver.session(database=database) as session:
        if not await session.execute_read(_empty):
            raise ValueError("Choose an empty Neo4j database dedicated to the new book")
        await session.execute_read(_check_schema, fresh=True)


class Neo4jGraph:
    def __init__(self, driver: AsyncDriver, database: str, project: Project) -> None:
        self.driver = driver
        self.database = database
        self.identity = project.identity
        self.digest = project.digest
        self.entities = [
            {"name": entity.name, "kind": entity.kind, "description": entity.description}
            for entity in project.book.outline.entities
        ]

    async def _owner(self, transaction: AsyncManagedTransaction) -> None:
        result = await transaction.run("""
            MATCH (owner:SagaGraphOwner)
            RETURN owner.key, owner.version, owner.project_id, owner.digest
        """)
        owners = await result.values()
        if (
            owners != [["exclusive", 2, self.identity, self.digest]]
            or type(owners[0][1]) is not int
        ):
            raise ValueError("Neo4j ownership or plan mismatch. Use this project's database.")

    async def _history(self, transaction: AsyncManagedTransaction) -> list[str]:
        result = await transaction.run("""
            MATCH (chapter:Chapter)
            RETURN chapter.number, chapter.digest, properties(chapter).previous, chapter.project_id
            ORDER BY chapter.number
        """)
        history: list[str] = []
        async for number, digest, previous, project in result:
            if (
                type(number) is not int
                or number != len(history) + 1
                or project != self.identity
                or previous != (history[-1] if history else None)
                or not isinstance(digest, str)
            ):
                raise ValueError("Neo4j chapter history is inconsistent.")
            history.append(digest)
        return history

    async def open(self, accepted: list[str], pending: str | None) -> None:
        """Permit a single graph commit ahead of local publication after an interruption."""
        fresh = not accepted and pending is None
        async with self.driver.session(database=self.database) as session:
            try:
                if fresh:
                    await session.execute_write(_prepare)
                await session.execute_write(self._open, accepted, pending)
            except ConstraintError:
                raise ValueError("Neo4j project claim conflicts with existing data.") from None

    async def _open(
        self, transaction: AsyncManagedTransaction, accepted: list[str], pending: str | None
    ) -> None:
        claim = not accepted and pending is None and await _empty(transaction)
        if not claim:
            await self._owner(transaction)
        await _check_schema(transaction)
        if claim:
            await transaction.run(
                """
                CREATE (:SagaGraphOwner {
                    key: 'exclusive', version: 2, project_id: $identity, digest: $digest
                })
                WITH 1 AS claim
                UNWIND $entities AS entry
                CREATE (entity:Entity {project_id: $identity})
                SET entity += entry
                """,
                identity=self.identity,
                digest=self.digest,
                entities=self.entities,
            )
            await self._owner(transaction)
            inventory = await transaction.run("MATCH (n) RETURN count(n) AS total")
            if (await inventory.single(strict=True))["total"] != len(self.entities) + 1:
                raise ValueError("Neo4j received unrelated data during the project claim.")
        result = await transaction.run("""
            MATCH (entity:Entity)
            RETURN entity.name, entity.kind, entity.description, entity.project_id
        """)
        expected = [
            [entity["name"], entity["kind"], entity["description"], self.identity]
            for entity in self.entities
        ]
        if sorted(await result.values(), key=lambda row: str(row[0])) != sorted(expected):
            raise ValueError("Neo4j catalog differs from the selected plan.")
        history = await self._history(transaction)
        if history != accepted and (pending is None or history != [*accepted, pending]):
            raise ValueError("Neo4j chapter history differs from the local publication record.")

    def _expected_copy(self, chapters: list[Publication]) -> tuple[_Inventory, _Inventory]:
        owner: dict[str, object] = {"project_id": self.identity}
        nodes: _Inventory = {
            ("SagaGraphOwner", "exclusive"): dict(
                owner, key="exclusive", version=2, digest=self.digest
            ),
        }
        edges: _Inventory = {}
        for entity in self.entities:
            nodes["Entity", entity["name"]] = {**owner, **entity}
        previous = None
        for number, chapter in enumerate(chapters, 1):
            if (
                chapter.number != number
                or chapter.project != self.digest
                or chapter.previous != previous
            ):
                raise ValueError("Invalid repair publication history.")
            chapter_key = ("Chapter", number)
            previous = chapter.digest
            properties = nodes[chapter_key] = dict(
                owner,
                number=number,
                digest=previous,
                summary=chapter.review.summary or chapter.review.recap,
            )
            if chapter.previous:
                properties["previous"] = chapter.previous
            if chapter.embedding:
                properties["embedding"] = chapter.embedding
            for index, source in enumerate(chapter.scenes):
                scene_key = ("Scene", number, index + 1)
                scene = nodes[scene_key] = dict(
                    owner,
                    chapter=number,
                    number=index + 1,
                    event=chapter.review.events[index],
                    source=source,
                )
                if chapter.viewpoints:
                    scene["viewpoint"] = chapter.viewpoints[index]
                if chapter.scene_embeddings:
                    scene["embedding"] = chapter.scene_embeddings[index]
                edges[chapter_key, "HAS_SCENE", scene_key] = owner
                for name in chapter.mentions[index]:
                    edges[scene_key, "MENTIONS", ("Entity", name)] = owner
            for position, fact in enumerate(chapter.review.facts, 1):
                detail = fact.model_dump(exclude={"subject", "target"}, exclude_unset=True)
                edges[
                    ("Entity", fact.subject), "FACT", ("Entity", fact.target), number, position
                ] = dict(
                    owner,
                    chapter=number,
                    position=position,
                    source=chapter.scenes[fact.scene - 1],
                    **detail,
                )
        return nodes, edges

    async def verify_copy(self, chapters: list[Publication]) -> None:
        """Require the whole destination graph to match the sealed copy, without claiming it."""
        async with self.driver.session(database=self.database, fetch_size=128) as session:
            await session.execute_read(self._verify_copy, chapters)

    async def _verify_copy(
        self, transaction: AsyncManagedTransaction, chapters: list[Publication]
    ) -> None:
        await _check_schema(transaction)
        nodes, edges = self._expected_copy(chapters)
        # Element IDs stay within this transaction. Never fetch a scene vector once per mention.
        identifiers: dict[str, tuple[object, ...]] = {}
        result = await transaction.run("MATCH (n) RETURN elementId(n), labels(n), properties(n)")
        async for identifier, labels, fields in result:
            if len(labels) != 1 or labels[0] not in _IDENTIFIERS:
                raise ValueError("Unexpected node in the repaired graph.")
            label = labels[0]
            values = tuple(fields.get(field) for field in _IDENTIFIERS[label])
            if not all(type(value) in (int, str) for value in values):
                raise ValueError(f"Invalid {label} identity in the repaired graph.")
            key = (label, *values)
            if not _matches(nodes.pop(key, None), fields):
                raise ValueError(f"Repaired {label} differs from the local publication record.")
            identifiers[identifier] = key
        if nodes:
            raise ValueError("Missing node in the repaired graph.")

        result = await transaction.run("""
            MATCH (a)-[r]->(b) RETURN elementId(a), type(r), elementId(b), properties(r)
        """)
        async for start, kind, end, fields in result:
            edge: tuple[object, ...] = (identifiers.get(start), kind, identifiers.get(end))
            if kind == "FACT":
                if (
                    type(fields.get("chapter")) is not int
                    or type(fields.get("position")) is not int
                ):
                    raise ValueError("Invalid fact identity in the repaired graph.")
                edge += (fields["chapter"], fields["position"])
            if not _matches(edges.pop(edge, None), fields):
                raise ValueError("Repaired relationship differs from the local publication record.")
        if edges:
            raise ValueError("Missing relationship in the repaired graph.")

    async def publish(self, chapter: Publication) -> None:
        if chapter.project != self.digest:
            raise ValueError("Chapter belongs to another project.")
        async with self.driver.session(database=self.database) as session:
            try:
                await session.execute_write(self._publish, chapter)
            except ConstraintError:
                raise ValueError("Neo4j chapter or scene conflicts with existing data.") from None

    async def _publish(self, transaction: AsyncManagedTransaction, chapter: Publication) -> None:
        # Serialize writers before inspecting the chapter sequence under read committed isolation.
        await transaction.run(
            """
            MATCH (owner:SagaGraphOwner {key: 'exclusive', project_id: $identity, digest: $digest})
            SET owner.version = owner.version
            """,
            identity=self.identity,
            digest=self.digest,
        )
        await self._owner(transaction)
        await _check_schema(transaction)
        history = await self._history(transaction)
        if history and chapter.number == len(history) and chapter.digest == history[-1]:
            return
        previous = history[-1] if history else None
        if chapter.number != len(history) + 1 or chapter.previous != previous:
            raise ValueError("Chapter conflicts with the accepted Neo4j sequence.")
        await self._write_scenes(transaction, chapter)
        if chapter.review.facts:
            await self._write_facts(transaction, chapter)

    async def _write_scenes(
        self, transaction: AsyncManagedTransaction, chapter: Publication
    ) -> None:
        result = await transaction.run(
            """
            CREATE (chapter:Chapter {
                project_id: $identity, number: $number, digest: $digest, previous: $previous,
                summary: $summary, embedding: $embedding
            })
            WITH chapter
            UNWIND range(1, size($events)) AS position
            CREATE (chapter)-[:HAS_SCENE {project_id: $identity}]->(scene:Scene {
                project_id: $identity, chapter: $number, number: position, event: $events[position-1],
                source: $sources[position-1], viewpoint: $viewpoints[position-1],
                embedding: $vectors[position-1]
            })
            WITH scene, position
            CALL (scene, position) {
                UNWIND $mentions[position-1] AS name
                MATCH (entity:Entity {project_id: $identity, name: name})
                CREATE (scene)-[:MENTIONS {project_id: $identity}]->(entity)
                RETURN count(*) AS linked
            }
            RETURN count(*) AS scenes, sum(linked) AS mentions
            """,
            identity=self.identity,
            number=chapter.number,
            previous=chapter.previous,
            digest=chapter.digest,
            summary=chapter.review.summary or chapter.review.recap,
            events=chapter.review.events,
            mentions=chapter.mentions,
            embedding=chapter.embedding or None,
            vectors=chapter.scene_embeddings,
            viewpoints=chapter.viewpoints,
            sources=chapter.scenes,
        )
        written = await result.single(strict=True)
        if written["scenes"] != len(chapter.review.events):
            raise ValueError("Neo4j did not store every scene.")
        if written["mentions"] != sum(map(len, chapter.mentions)):
            raise ValueError("Neo4j did not link every named entity.")

    async def _write_facts(
        self, transaction: AsyncManagedTransaction, chapter: Publication
    ) -> None:
        facts = [fact.model_dump(exclude_unset=True) for fact in chapter.review.facts]
        result = await transaction.run(
            """
            UNWIND range(0, size($facts) - 1) AS position
            WITH position, $facts[position] AS item
            MATCH (scene:Scene {project_id: $identity, chapter: $number, number: item.scene})
            MATCH (subject:Entity {project_id: $identity, name: item.subject, kind: 'character'})
            WHERE scene.viewpoint = subject.name OR (scene)-[:MENTIONS]->(subject)
            MATCH (target:Entity {project_id: $identity, name: item.target})
            WHERE scene.viewpoint = target.name OR (scene)-[:MENTIONS]->(target)
            CREATE (subject)-[:FACT {
                project_id: $identity, chapter: $number, scene: item.scene,
                position: position + 1, detail: item.detail, kind: item.kind,
                paragraph: item.paragraph, source: scene.source
            }]->(target)
            RETURN count(*) AS written
            """,
            identity=self.identity,
            number=chapter.number,
            facts=facts,
        )
        if (await result.single(strict=True))["written"] != len(facts):
            raise ValueError("A story fact could not be linked to its scene and catalog entities.")

    async def recall(
        self, before: int, names: list[str], embedding: list[float], limit: int
    ) -> list[Reference]:
        """Return only source locations and scores. Sealed local records supply the text."""
        async with self.driver.session(database=self.database) as session:
            return await session.execute_read(self._recall, before, names, embedding, limit)

    async def _recall(
        self,
        transaction: AsyncManagedTransaction,
        before: int,
        names: list[str],
        embedding: list[float],
        limit: int,
    ) -> list[Reference]:
        await self._owner(transaction)
        if before == 1:
            return []
        result = await transaction.run(
            """
            MATCH (named:Entity {project_id: $identity})-[change {project_id: $identity}]-(:Entity {project_id: $identity})
            WHERE named.name IN $names AND type(change) = 'FACT'
              AND change.chapter < $before AND properties(change).paragraph > 0
            WITH collect(DISTINCT [change.chapter, change.scene]) AS changes
            MATCH (chapter:Chapter {project_id: $identity})
            WHERE chapter.number < $before
            MATCH (chapter)-[:HAS_SCENE {project_id: $identity}]->(scene:Scene {project_id: $identity})
            OPTIONAL MATCH (scene)-[:MENTIONS {project_id: $identity}]->
                 (entity:Entity {project_id: $identity})
            WHERE entity.name IN $names
            WITH chapter, scene, collect(DISTINCT entity.name) AS hits,
                 [chapter.number, scene.number] IN changes AS linked,
                 CASE WHEN size($vector) > 0
                      THEN vector.similarity.cosine(
                          coalesce(properties(scene).embedding,properties(chapter).embedding), $vector)
                      END AS score
            ORDER BY score DESC, linked DESC, size(hits) DESC, scene.number DESC
            WITH chapter.number AS number,
                 head(collect({scene: scene.number, score: score})) AS best,
                 collect(hits) AS groups, max(linked) AS related
            WITH number, best, related, size([name IN $names WHERE any(hits IN groups WHERE name IN hits)]) AS matches
            WHERE number = $before - 1 OR related OR matches > 0 OR size($vector) > 0
            RETURN number, best.scene AS scene, best.score AS similarity
            ORDER BY number = $before - 1 DESC, related DESC, matches DESC, similarity DESC, number DESC
            LIMIT $limit
            """,
            identity=self.identity,
            names=names,
            before=before,
            vector=embedding,
            limit=before if embedding and limit > 1 else limit,
        )
        ranked = [Reference.model_validate(row.data()) async for row in result]
        if embedding and any(item.similarity is None for item in ranked):
            raise ValueError("A selected scene has no valid semantic vector")
        if len(ranked) <= limit:
            return ranked
        # Reserve one place for a semantic match even when the protagonist appears everywhere.
        remaining = ranked[limit - 1 :]
        best = max(remaining, key=lambda item: item.similarity or 0.0)
        return [*ranked[: limit - 1], best]
