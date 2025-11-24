const todos=[
    {
        id:1,
        text:"what u name",
        isCompleted:true,
    },
    {
        id:2,
        text:"what my name",
        isCompleted:true,
    },
    {
        id:3,
        text:"what our name",
        isCompleted:false,
    }
]
const todoJSON=JSON.stringify(todos)
console.log(todoJSON)