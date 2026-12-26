-- ==============================================================================
-- EmbedRAG — Supabase pgvector Database Schema & Stored Procedures
-- ==============================================================================

-- 1. Enable the pgvector extension to work with embedding vectors
create extension if not exists vector;

-- 2. Drop existing objects if resetting schema (optional, safe initialization)
-- drop table if exists chat_messages cascade;
-- drop table if exists chat_sessions cascade;
-- drop table if exists documents cascade;
-- drop function if exists match_documents;

-- 3. Knowledge Base Documents Table
create table if not exists documents (
    id bigserial primary key,
    url text not null,
    title text not null,
    content text not null,
    metadata jsonb default '{}'::jsonb,
    embedding vector(1536) not null,
    created_at timestamptz default now()
);

-- 4. HNSW Index for ultra-fast cosine similarity search
create index if not exists documents_embedding_hnsw_idx 
on documents 
using hnsw (embedding vector_cosine_ops)
with (m = 16, ef_construction = 64);

-- 5. Chat Sessions Table (supports anonymous visitors and authenticated users)
create table if not exists chat_sessions (
    id uuid primary key default gen_random_uuid(),
    visitor_id text,
    metadata jsonb default '{}'::jsonb,
    created_at timestamptz default now()
);

-- 6. Chat Messages Table (stores conversation history + token & latency telemetry)
create table if not exists chat_messages (
    id bigserial primary key,
    session_id uuid not null references chat_sessions(id) on delete cascade,
    role text not null check (role in ('user', 'assistant', 'system')),
    content text not null,
    sources jsonb default '[]'::jsonb,
    tokens_used int default 0,
    latency_ms int default 0,
    created_at timestamptz default now()
);

-- 7. Query Performance Indexes
create index if not exists idx_chat_messages_session 
on chat_messages (session_id, created_at asc);

create index if not exists idx_documents_url 
on documents (url);

-- 8. Row Level Security (backend accesses tables via service role key)
alter table documents enable row level security;
alter table chat_sessions enable row level security;
alter table chat_messages enable row level security;

-- 9. Stored Procedure for Cosine Similarity Search
create or replace function match_documents (
    query_embedding vector(1536),
    match_threshold float default 0.35,
    match_count int default 4
)
returns table (
    id bigint,
    url text,
    title text,
    content text,
    similarity float
)
language plpgsql
stable
set search_path = public, pg_temp
as $$
begin
    return query
    select
        d.id,
        d.url,
        d.title,
        d.content,
        round((1 - (d.embedding <=> query_embedding))::numeric, 4)::float as similarity
    from documents d
    where 1 - (d.embedding <=> query_embedding) > match_threshold
    order by d.embedding <=> query_embedding asc
    limit match_count;
end;
$$;

